"""Training functions copied unchanged from the CL reference engine; no official-test IO."""
import os,json,hashlib,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from model import Model,optimizer
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(tmp,p)

def checkpoint(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,p)

def seedall(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)

def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def weights(u):
 _,inv,c=np.unique(u,return_inverse=True,return_counts=True);return (len(u)/(len(c)*c[inv])).astype('float32')

def scores(y,p,u):
 err=np.asarray(p,dtype='float64')-y;assert np.isfinite(err).all()
 sq=[np.mean(err[u==v]**2) for v in np.unique(u)];ab=[np.mean(abs(err[u==v])) for v in np.unique(u)]
 return dict(rmse=float(np.sqrt(np.mean(sq))),mae=float(np.mean(ab)),motors=len(sq),windows=len(y))

@torch.no_grad()
def predict(m,x,ts):
 m.eval();p=np.concatenate([m(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)])
 assert np.isfinite(p).all();return p*ts['scale']+ts['mean']

def evaluate(m,d,ts):return scores(d['y'],predict(m,d['x'],ts),d['u'])

def rng():return dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())

def restore(r):torch.set_rng_state(r['torch']);np.random.set_state(r['numpy']);random.setstate(r['python'])

def load(p):return torch.load(p,map_location='cpu',weights_only=False)

def penalty(m,ewc):
 return .5*sum((ewc['fisher'][k]*(v-ewc['anchor'][k]).square()).sum() for k,v in m.named_parameters())

def fit(m,d,seen,ts,sc,method,seed,task,path,ewc,buf,budget=None,interrupt=None):
 path.mkdir(parents=True,exist_ok=True);seedall(seed+task*10000);opt=optimizer(m,.0001)
 w=weights(d['u']);replay=method=='CL03_uniform_replay';bsize=192 if replay else 256
 if replay:
  bx=((buf['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32');by=((buf['y']-ts['mean'])/ts['scale']).astype('float32');bu=np.array([int(t)*10000+int(u) for t,u in zip(buf['task'],buf['u'])]);bw=weights(bu)
 gen=torch.Generator().manual_seed(seed+task*10000);replaygen=np.random.default_rng(seed+task*20000);history=[];best=float('inf');anchor=float('inf');wait=0;best_epoch=0;best_state=None;steps=0
 resume=path/'resume.pt'
 if resume.exists():
  z=load(resume);m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);history=z['history'];best=z['best'];anchor=z['anchor'];wait=z['wait'];best_epoch=z['best_epoch'];best_state=z['best_state'];steps=z['steps'];gen.set_state(z['generator']);replaygen.bit_generator.state=z['replay_rng'];restore(z['rng'])
 for epoch in range(len(history)+1,(budget or 100)+1):
  if budget is None and wait>=6:break
  start=time.monotonic();m.train();order=torch.randperm(len(d['u']),generator=gen).numpy();tot=np.zeros(4);n=0;rpcount=0;maxgrad=0
  for offset in range(0,len(order),bsize):
   ix=order[offset:offset+bsize];opt.zero_grad(set_to_none=True);p=m(torch.from_numpy(d['x'][ix]));lc=(torch.from_numpy(w[ix])*(p-torch.from_numpy(d['z'][ix])).square()).mean();lr=torch.tensor(0.);le=torch.tensor(0.)
   if replay:
    nr=max(1,int(round(len(ix)/3)));ri=replaygen.integers(0,len(bx),nr);rp=m(torch.from_numpy(bx[ri]));lr=(torch.from_numpy(bw[ri])*(rp-torch.from_numpy(by[ri])).square()).mean();rpcount+=nr
   if method=='CL02_online_ewc':le=penalty(m,ewc)
   loss=(.75*lc+.25*lr if replay else lc)+10*le
   assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
   gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);maxgrad=max(maxgrad,float(gn));opt.step();steps+=1;tot+=np.array([float(v.detach()) for v in [lc,lr,le,loss]])*len(ix);n+=len(ix)
  train=evaluate(m,d,ts);row=dict(epoch=epoch,steps=steps,current_exposure=n,replay_exposure=rpcount,current_loss=tot[0]/n,replay_loss=tot[1]/n,ewc_loss=tot[2]/n,total_loss=tot[3]/n,train_rmse=train['rmse'],max_gradient_norm=maxgrad,seconds=time.monotonic()-start)
  if budget is None:
   vals=[evaluate(m,v,ts)['rmse'] for v in seen];value=float(np.mean(vals));row.update(validation_rmse=value,validation_by_task=vals)
   if value<best:best=value;best_epoch=epoch;best_state=state(m)
   if anchor-value>=.05:anchor=value;wait=0
   else:wait+=1
  history.append(row)
  checkpoint(resume,dict(model=state(m),optimizer=opt.state_dict(),history=history,best=best,anchor=anchor,wait=wait,best_epoch=best_epoch,best_state=best_state,steps=steps,generator=gen.get_state(),replay_rng=replaygen.bit_generator.state,rng=rng()))
  pd.DataFrame(history).to_csv(path/'history.csv',index=False)
  print(path,epoch,'train',round(train['rmse'],3),'val',round(row.get('validation_rmse',float('nan')),3),flush=True)
  if interrupt and epoch==interrupt:return None
 if budget is None:m.load_state_dict(best_state)
 else:best_epoch=len(history)
 checkpoint(path/'weights.pt',state(m));save(path/'fit.json',dict(best_epoch=best_epoch,epochs=len(history),steps=steps,training_engines=list(map(int,np.unique(d['u']))),training_metrics=evaluate(m,d,ts),best_validation_rmse=best if budget is None else None,weights_sha256=sha(path/'weights.pt')))
 resume.unlink(missing_ok=True);return best_epoch
