"""Isolated offline sequential CL; no official-test access during training."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
import json,hashlib,random,time,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from model import Model,optimizer
ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT.parent))
from girdiler import portable_hashes, RAW, task1_dir
CFG=json.loads((ROOT/'config/protocol.json').read_text());ARCH='cnn_self_attention_last'
SENSORS=CFG['sensors'];DEVICE='cpu'
EWC_METHODS={'CL02_online_ewc','CL04_ewc_uniform_replay'}
REPLAY_METHODS={'CL03_uniform_replay','CL04_ewc_uniform_replay','CL06_residual_priority_replay','CL07_forgetting_priority_replay'}
PRIORITY_METHODS={'CL06_residual_priority_replay','CL07_forgetting_priority_replay'}
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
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
def folds(t):return json.loads((ROOT/f'config/FD00{t}_folds.json').read_text())['folds']
def ids(t,fold,inner):
 f=folds(t)[fold-1];g=f if inner==0 else f['inner_folds'][inner-1]
 a,b=g['training_engines'],g['validation_engines'];assert not set(a)&set(b)
 if inner:assert not (set(a)|set(b))&set(f['validation_engines'])
 return a,b
def raw(t):
 p=RAW/f'train_FD00{t}.txt';assert sha(p)==CFG['source_hashes'][f'FD00{t}'];return np.loadtxt(p)
def dataset(t,fold,inner,sc,ts):
 a,b=ids(t,fold,inner);r=raw(t);x=[];ys=[];us=[];ends=[]
 for u in sorted(set(a)|set(b)):
  g=r[r[:,0]==u];assert np.array_equal(g[:,1],np.arange(1,len(g)+1))
  for end in range(40,len(g)+1,5):x.append(g[end-40:end,np.array(SENSORS)+4]);ys.append(min(125,len(g)-end));us.append(u);ends.append(end)
 xx=np.asarray(x,dtype='float32');u=np.array(us);y=np.array(ys,dtype='float32')
 xx=((xx-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32')
 assert np.isfinite(xx).all();z=(y-ts['mean'])/ts['scale']
 def take(mask):return dict(x=xx[mask],y=y[mask],z=z[mask],u=u[mask],end=np.array(ends)[mask],task=t)
 return take(np.isin(u,a)),take(np.isin(u,b))
@torch.no_grad()
def predict(m,x,ts):
 m.eval();p=np.concatenate([m(torch.from_numpy(x[i:i+256])).numpy() for i in range(0,len(x),256)])
 assert np.isfinite(p).all();return p*ts['scale']+ts['mean']
def evaluate(m,d,ts):return scores(d['y'],predict(m,d['x'],ts),d['u'])
def rng():return dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
def restore(r):torch.set_rng_state(r['torch']);np.random.set_state(r['numpy']);random.setstate(r['python'])
def load(p):return torch.load(p,map_location='cpu',weights_only=False)
def task1(fold,seed,inner):
 p=task1_dir(fold,seed,inner)
 rec=json.loads((p/'result.json').read_text());a,b=ids(1,fold,inner)
 assert rec['identity']['training_engines']==sorted(a)
 assert rec['identity']['validation_engines']==(sorted(b) if inner else [])
 for n in ['weights.pt','history.csv','scaler.json','target_scaler.json','checkpoint_metrics.json']:assert sha(p/n)==rec['files'][n]
 sc=json.loads((p/'scaler.json').read_text());ts=json.loads((p/'target_scaler.json').read_text());assert sc['fitted_engines']==ts['fitted_engines']==sorted(a)
 rr=raw(1);fit=StandardScaler().fit(rr[np.isin(rr[:,0],a)][:,np.array(SENSORS)+4]);np.testing.assert_allclose(fit.mean_,sc['mean'],rtol=0,atol=1e-10);np.testing.assert_allclose(fit.scale_,sc['scale'],rtol=0,atol=1e-10)
 tr,va=dataset(1,fold,inner,sc,ts);w=weights(tr['u']).astype('float64');mean=np.average(tr['y'].astype('float64'),weights=w);std=np.sqrt(np.average((tr['y'].astype('float64')-mean)**2,weights=w));np.testing.assert_allclose([mean,std],[ts['mean'],ts['scale']],rtol=0,atol=1e-10)
 seedall(seed);m=Model(ARCH);initial=state(m);m.load_state_dict(torch.load(p/'weights.pt',weights_only=True));return m,sc,ts,tr,va,rec,initial

def fisher(m,d,seed,limit=2048):
 """Motor-balanced empirical Fisher: average squared per-example Gaussian NLL gradients."""
 start=time.monotonic();gen=np.random.default_rng(seed);units=np.unique(d['u']);n=min(limit,len(d['u']));quota=np.full(len(units),n//len(units));quota[:n%len(units)]+=1;gen.shuffle(quota)
 selected=[];ws=[]
 if len(d['u'])<=limit:
  selected=list(range(len(d['u'])));ws=list(weights(d['u'])/len(d['u']))
 else:
  for u,k in zip(units,quota):
   ix=np.flatnonzero(d['u']==u);sel=gen.choice(ix,int(k),replace=len(ix)<k);selected.extend(sel);ws.extend([1/(len(units)*int(k))]*int(k))
 m.eval();params={k:v.detach().requires_grad_(True) for k,v in m.named_parameters()};buffers=dict(m.named_buffers());acc={k:torch.zeros_like(v) for k,v in params.items()}
 def loss(par,x,y):
  out=torch.func.functional_call(m,(par,buffers),(x.unsqueeze(0),)).squeeze();return .5*(out-y).square()
 grad=torch.func.grad(loss);batched=torch.func.vmap(grad,in_dims=(None,0,0),randomness='error')
 for startidx in range(0,len(selected),16):
  ix=np.array(selected[startidx:startidx+16]);g=batched(params,torch.from_numpy(d['x'][ix]),torch.from_numpy(d['z'][ix]));ww=torch.tensor(ws[startidx:startidx+16],dtype=torch.float32)
  for k,v in g.items():acc[k]+=(v.detach().square()*ww.reshape((-1,)+(1,)*(v.ndim-1))).sum(0)
 for v in acc.values():assert torch.isfinite(v).all() and (v>=0).all()
 flat=torch.cat([v.flatten() for v in acc.values()]);stats=dict(samples=len(selected),unique_samples=len(set(selected)),engines=list(map(int,units)),seconds=time.monotonic()-start,minimum=float(flat.min()),maximum=float(flat.max()),mean=float(flat.mean()),median=float(flat.median()),std=float(flat.std()),near_zero_fraction=float((flat<1e-12).float().mean()))
 return acc,stats

def base_update_buffer(old,d,sc,seed):
 """Only old buffer + current training samples; deleted historical samples are inaccessible."""
 gen=np.random.default_rng(seed);tasks=list(range(1,d['task']+1));pool={}
 if old is not None:
  for task,u in sorted(set(zip(old['task'],old['u']))):pool[(int(task),int(u))]=np.flatnonzero((old['task']==task)&(old['u']==u))
 current_units=np.unique(d['u']);available={t:sorted(k[1] for k in pool if k[0]==t) for t in tasks};available[d['task']]=list(map(int,current_units))
 q={t:min(len(available[t]),80//len(tasks)+(i<80%len(tasks))) for i,t in enumerate(tasks)}
 while sum(q.values())<min(80,sum(map(len,available.values()))):
  for t in tasks:
   if sum(q.values())>=80:break
   if q[t]<len(available[t]):q[t]+=1
 chosen=[]
 for t in tasks:chosen.extend((t,int(u)) for u in gen.choice(available[t],q[t],replace=False))
 caps={k:len(np.flatnonzero(d['u']==k[1])) if k[0]==d['task'] else len(pool[k]) for k in chosen}
 counts={k:0 for k in chosen}
 while sum(counts.values())<min(2000,sum(caps.values())):
  for k in chosen:
   if sum(counts.values())>=2000:break
   if counts[k]<caps[k]:counts[k]+=1
 xs=[];ys=[];us=[];ts=[];ends=[]
 # Recover raw floats from current normalized windows is NOT exact; retrieve raw rows instead.
 rr=raw(d['task']);lookup={int(u):rr[rr[:,0]==u][:,np.array(SENSORS)+4].astype('float32') for u in current_units}
 for k in chosen:
  t,u=k;ix=np.flatnonzero(d['u']==u) if t==d['task'] else pool[k];ix=gen.choice(ix,counts[k],replace=False)
  for j in ix:
   if t==d['task']:
    end=int(d['end'][j]);xs.append(lookup[u][end-40:end]);ys.append(d['y'][j]);ends.append(end)
   else:xs.append(old['x'][j]);ys.append(old['y'][j]);ends.append(old['end'][j])
   ts.append(t);us.append(u)
 out=dict(x=np.stack(xs).astype('float32'),y=np.array(ys,dtype='float32'),task=np.array(ts),u=np.array(us),end=np.array(ends))
 assert len(xs)<=2000 and len(chosen)<=80 and len(set(zip(ts,us,ends)))==len(xs)
 return out

def update_buffer(old,d,sc,seed,m=None,ts=None,method=None):
 out=base_update_buffer(old,d,sc,seed)
 if method=='CL07_forgetting_priority_replay':
  assert m is not None and ts is not None
  bx=((out['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32')
  refs=np.abs(out['y']-predict(m,bx,ts)).astype('float64')
  if old is not None:
   lookup={tuple(map(int,k)):float(v) for k,v in zip(zip(old['task'],old['u'],old['end']),old['reference_error'])}
   for i,k in enumerate(zip(out['task'],out['u'],out['end'])):
    if k[0]<d['task']:
     assert tuple(map(int,k)) in lookup
     refs[i]=lookup[tuple(map(int,k))]
  out['reference_error']=refs
 return out

def replay_distribution(buf,errors,method):
 n=len(buf['y']);assert n>0
 if method not in PRIORITY_METHODS:return np.full(n,1/n,dtype='float64')
 errors=np.asarray(errors,dtype='float64');assert errors.shape==(n,) and np.isfinite(errors).all() and (errors>=0).all()
 residual=errors if method=='CL06_residual_priority_replay' else np.maximum(0,errors-buf['reference_error'])
 priority=(residual+.001)**.6
 keys=np.stack([buf['task'],buf['u']],axis=1);_,inverse=np.unique(keys,axis=0,return_inverse=True);nm=inverse.max()+1
 probabilities=np.zeros(n,dtype='float64')
 for j in range(nm):
  ix=inverse==j;probabilities[ix]=priority[ix]/priority[ix].sum()/nm
 assert np.isfinite(probabilities).all() and (probabilities>0).all() and np.isclose(probabilities.sum(),1)
 return probabilities

def sample_replay(gen,buf,probs,n,method):
 if method not in PRIORITY_METHODS:return gen.integers(0,len(buf['y']),n)
 keys=np.stack([buf['task'],buf['u']],axis=1);_,inverse=np.unique(keys,axis=0,return_inverse=True);nm=inverse.max()+1
 motors=gen.integers(0,nm,n);result=np.empty(n,dtype=np.int64)
 for j in np.unique(motors):
  positions=np.flatnonzero(motors==j);ix=np.flatnonzero(inverse==j);conditional=probs[ix]/probs[ix].sum()
  result[positions]=gen.choice(ix,len(positions),replace=True,p=conditional)
 return result

def penalty(m,ewc):
 return .5*sum((ewc['fisher'][k]*(v-ewc['anchor'][k]).square()).sum() for k,v in m.named_parameters())

def fit(m,d,seen,ts,sc,method,seed,task,path,ewc,buf,budget=None,interrupt=None):
 path.mkdir(parents=True,exist_ok=True);seedall(seed+task*10000);opt=optimizer(m,.0001)
 w=weights(d['u']);replay=method in REPLAY_METHODS;priority=method in PRIORITY_METHODS;bsize=192 if replay else 256
 if replay:
  bx=((buf['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32');by=((buf['y']-ts['mean'])/ts['scale']).astype('float32');bu=np.array([int(t)*10000+int(u) for t,u in zip(buf['task'],buf['u'])]);bw=weights(bu)
 gen=torch.Generator().manual_seed(seed+task*10000);replaygen=np.random.default_rng(seed+task*20000);history=[];best=float('inf');anchor=float('inf');wait=0;best_epoch=0;best_state=None;steps=0;trace=[]
 current_errors=np.abs(predict(m,bx,ts)-buf['y']).astype('float64') if priority else None
 resume=path/'resume.pt'
 if resume.exists():
  z=load(resume);m.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);history=z['history'];best=z['best'];anchor=z['anchor'];wait=z['wait'];best_epoch=z['best_epoch'];best_state=z['best_state'];steps=z['steps'];gen.set_state(z['generator']);replaygen.bit_generator.state=z['replay_rng'];trace=z['trace'];current_errors=z['current_errors'];restore(z['rng'])
 for epoch in range(len(history)+1,(budget or 100)+1):
  if budget is None and wait>=6:break
  start=time.monotonic();m.train();order=torch.randperm(len(d['u']),generator=gen).numpy();tot=np.zeros(4);n=0;rpcount=0;maxgrad=0
  probs=replay_distribution(buf,current_errors,method) if replay else None
  counts=np.zeros(len(buf['y']),dtype=np.int64) if replay else None
  start_errors=None if current_errors is None else current_errors.copy()
  for offset in range(0,len(order),bsize):
   ix=order[offset:offset+bsize];opt.zero_grad(set_to_none=True);p=m(torch.from_numpy(d['x'][ix]));lc=(torch.from_numpy(w[ix])*(p-torch.from_numpy(d['z'][ix])).square()).mean();lr=torch.tensor(0.);le=torch.tensor(0.)
   if replay:
    nr=max(1,int(round(len(ix)/3)));ri=sample_replay(replaygen,buf,probs,nr,method);np.add.at(counts,ri,1);rp=m(torch.from_numpy(bx[ri]));errors=(rp-torch.from_numpy(by[ri])).square()
    lr=errors.mean() if priority else (torch.from_numpy(bw[ri])*errors).mean();rpcount+=nr
   if method in EWC_METHODS:le=penalty(m,ewc)
   loss=(.75*lc+.25*lr if replay else lc)+10*le
   assert torch.isfinite(loss);loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
   gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);maxgrad=max(maxgrad,float(gn));opt.step();steps+=1;tot+=np.array([float(v.detach()) for v in [lc,lr,le,loss]])*len(ix);n+=len(ix)
  train=evaluate(m,d,ts);row=dict(epoch=epoch,steps=steps,current_exposure=n,replay_exposure=rpcount,current_loss=tot[0]/n,replay_loss=tot[1]/n,ewc_loss=tot[2]/n,total_loss=tot[3]/n,train_rmse=train['rmse'],max_gradient_norm=maxgrad,seconds=time.monotonic()-start)
  if budget is None:
   vals=[evaluate(m,v,ts)['rmse'] for v in seen];value=float(np.mean(vals));row.update(validation_rmse=value,validation_by_task=vals)
   if value<best:best=value;best_epoch=epoch;best_state=state(m)
   if anchor-value>=.05:anchor=value;wait=0
   else:wait+=1
  priority_start=time.monotonic()
  if priority:current_errors=np.abs(predict(m,bx,ts)-buf['y']).astype('float64')
  row['priority_update_seconds']=time.monotonic()-priority_start
  if replay:
   trace.append(dict(epoch=epoch,probabilities=probs,counts=counts,start_errors=start_errors,end_errors=None if current_errors is None else current_errors.copy()))
   row.update(replay_unique=int((counts>0).sum()),probability_ess=float(1/(probs**2).sum()),probability_min=float(probs.min()),probability_max=float(probs.max()))
  history.append(row)
  checkpoint(resume,dict(model=state(m),optimizer=opt.state_dict(),history=history,best=best,anchor=anchor,wait=wait,best_epoch=best_epoch,best_state=best_state,steps=steps,generator=gen.get_state(),replay_rng=replaygen.bit_generator.state,rng=rng(),trace=trace,current_errors=current_errors))
  pd.DataFrame(history).to_csv(path/'history.csv',index=False)
  print(path,epoch,'train',round(train['rmse'],3),'val',round(row.get('validation_rmse',float('nan')),3),flush=True)
  if interrupt and epoch==interrupt:return None
 if budget is None:m.load_state_dict(best_state)
 else:best_epoch=len(history)
 checkpoint(path/'weights.pt',state(m));save(path/'fit.json',dict(best_epoch=best_epoch,epochs=len(history),steps=steps,training_engines=list(map(int,np.unique(d['u']))),training_metrics=evaluate(m,d,ts),best_validation_rmse=best if budget is None else None,weights_sha256=sha(path/'weights.pt')))
 if replay:checkpoint(path/'replay_trace.pt',trace)
 resume.unlink(missing_ok=True);return best_epoch

def chain(method,fold,seed,inner):
 out=ROOT/'results'/method/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}';out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():
  done=json.loads((out/'complete.json').read_text())
  for name,h in portable_hashes(done['files']).items():assert sha(out/name)==h
  print('SKIP',out,flush=True);return
 lock=out/'.lock';lock.mkdir();save(lock/'owner.json',dict(pid=os.getpid(),started=time.time()))
 try:
  m,sc,ts,tr,va,rec,initial=task1(fold,seed,inner);save(out/'scaler.json',sc);save(out/'target_scaler.json',ts);checkpoint(out/'initial_weights.pt',initial)
  seen=[va];trainsets=[tr];statepath=out/'task_1/state.pt'
  if statepath.exists():z=load(statepath)
  else:
   z=dict(model=state(m),ewc=None,buffer=None,best_epoch=rec['best_epoch'])
   if method in EWC_METHODS:f,stats=fisher(m,tr,seed+1000);z['ewc']=dict(fisher=f,anchor=state(m));save(out/'task_1/fisher_statistics.json',stats)
   if method in REPLAY_METHODS:z['buffer']=update_buffer(None,tr,sc,seed+1000,m,ts,method)
   checkpoint(statepath,z)
  for task in [2,3,4]:
   tr,va=dataset(task,fold,inner,sc,ts);seen.append(va);trainsets.append(tr);p=out/f'task_{task}'
   save(p/'input_audit.json',dict(task=task,training_engines=list(map(int,np.unique(tr['u']))),validation_engines=list(map(int,np.unique(va['u']))),scaler_fit_engines=sc['fitted_engines'],scaler_task=1,train_max_abs_standardized=float(np.max(abs(tr['x']))),train_windows=len(tr['u']),validation_windows=len(va['u'])))
   if (p/'state.pt').exists():z=load(p/'state.pt');m.load_state_dict(z['model']);continue
   m.load_state_dict(z['model']);budget=None
   if inner==0:
    records=[json.loads((out.parent/f'inner_{i}'/f'task_{task}/fit.json').read_text())['best_epoch'] for i in [1,2,3]];budget=int(np.median(records));save(p/'epoch_selection.json',dict(inner_epochs=records,median_epoch=budget))
   if (p/'fit.json').exists():
    rec=json.loads((p/'fit.json').read_text());assert sha(p/'weights.pt')==rec['weights_sha256'];m.load_state_dict(torch.load(p/'weights.pt',weights_only=True));epoch=rec['best_epoch']
   else:epoch=fit(m,tr,seen,ts,sc,method,seed,task,p,z['ewc'],z['buffer'],budget)
   new=dict(model=state(m),ewc=None,buffer=None,best_epoch=epoch)
   if method in EWC_METHODS:
    f,stats=fisher(m,tr,seed+task*1000);new['ewc']=dict(fisher={k:v+z['ewc']['fisher'][k] for k,v in f.items()},anchor=state(m));save(p/'fisher_statistics.json',stats)
   if method in REPLAY_METHODS:new['buffer']=update_buffer(z['buffer'],tr,sc,seed+task*1000,m,ts,method)
   checkpoint(p/'state.pt',new);z=new
  # Evaluation is retrospective, after chain checkpoints have all been frozen.
  records=[];prediction_rows=[]
  for stage in [0,1,2,3,4]:
   m.load_state_dict(initial if stage==0 else load(out/f'task_{stage}/state.pt')['model'])
   for t,v in enumerate(seen,1):
    if stage!=0 and t>stage+1:continue
    pred=predict(m,v['x'],ts);records.append(dict(stage=stage,task=t,**scores(v['y'],pred,v['u'])))
    df=pd.DataFrame(dict(stage=stage,task=t,unit=v['u'],end=v['end'],target=v['y'],prediction=pred));prediction_rows.append(df)
  pd.DataFrame(records).to_csv(out/'evaluation.csv',index=False);pd.concat(prediction_rows).to_csv(out/'predictions.csv',index=False)
  files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='complete.json' and '.lock' not in p.parts}
  save(out/'complete.json',dict(passed=True,method=method,fold=fold,seed=seed,inner=inner,files=files))
 finally:
  (lock/'owner.json').unlink(missing_ok=True);lock.rmdir()
