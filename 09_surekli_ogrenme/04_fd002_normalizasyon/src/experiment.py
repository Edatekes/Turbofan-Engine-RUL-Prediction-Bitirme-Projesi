"""Paired FD002 adaptation, changing only sensor normalization between arms."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import training as E
from model import Model
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent/'01_temel_yontemler'
import sys
sys.path.insert(0,str(ROOT.parent))
from dosya_kilidi import process_lock
from girdiler import RAW, REPO, task1_dir
CFG=E.json.loads((ROOT/'protocol.json').read_text());SENSORS=CFG['sensors'];COLS=np.array(SENSORS)+4

def read(p):return E.json.loads(Path(p).read_text())
def ids(fold,inner):
 f=read(BASE/'config/FD002_folds.json')['folds'][fold-1];g=f if inner==0 else f['inner_folds'][inner-1]
 a,b=g['training_engines'],g['validation_engines'];assert not set(a)&set(b)
 if inner:assert not (set(a)|set(b))&set(f['validation_engines'])
 return a,b

def raw():
 p=RAW/'train_FD002.txt';assert E.sha(p)==CFG['train_fd002_sha256'];r=np.loadtxt(p)
 assert r.shape[1]==26 and np.isfinite(r).all();assert len(np.unique(r[:,0]))==260
 return r

def fit_condition(r,train_ids):
 z=r[np.isin(r[:,0],train_ids)];op=StandardScaler().fit(z[:,2:5]);k=KMeans(n_clusters=6,n_init=20,random_state=42).fit(op.transform(z[:,2:5]))
 rawcenters=op.inverse_transform(k.cluster_centers_);order=np.lexsort((rawcenters[:,2],rawcenters[:,1],rawcenters[:,0]));centers=k.cluster_centers_[order]
 # Saved canonical centers are sufficient for deterministic prediction.
 c=np.argmin(((op.transform(z[:,2:5])[:,None,:]-centers[None,:,:])**2).sum(2),axis=1)
 norms={}
 for i in range(6):
  vals=z[c==i][:,COLS];assert len(vals)>0
  s=StandardScaler().fit(vals)
  norms[str(i)]=dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),variance=s.var_.tolist(),rows=len(vals))
 return dict(training_engines=sorted(train_ids),op_mean=op.mean_.tolist(),op_scale=op.scale_.tolist(),centers=centers.tolist(),raw_centers=rawcenters[order].tolist(),sensors=norms,random_state=42,n_init=20)

def condition_ids(r,p):
 op=(r[:,2:5]-p['op_mean'])/p['op_scale']
 return np.argmin(((op[:,None,:]-np.array(p['centers'])[None,:,:])**2).sum(2),axis=1)

def transform(r,arm,sc,cond):
 vals=r[:,COLS].astype('float32') # Same raw-sensor precision as reference CL engine.
 if arm=='frozen_fd001':out=(vals-np.array(sc['mean']))/np.array(sc['scale'])
 else:
  c=condition_ids(r,cond);out=np.empty(vals.shape,dtype='float64')
  for i in range(6):
   n=cond['sensors'][str(i)];out[c==i]=(vals[c==i]-n['mean'])/n['scale']
 out=out.astype('float32');assert np.isfinite(out).all();return out

def dataset(r,train_ids,validation_ids,arm,sc,ts,cond):
 xs=[];ys=[];units=[];ends=[];conditions=[]
 for u in sorted(set(train_ids)|set(validation_ids)):
  g=r[r[:,0]==u];assert np.array_equal(g[:,1],np.arange(1,len(g)+1))
  zz=transform(g,arm,sc,cond);cc=condition_ids(g,cond)
  for end in range(40,len(g)+1,5):
   xs.append(zz[end-40:end]);ys.append(min(125,len(g)-end));units.append(u);ends.append(end);conditions.append(int(cc[end-1])+1)
 u=np.array(units);y=np.array(ys,dtype='float32');x=np.stack(xs);z=(y-ts['mean'])/ts['scale']
 def take(mask):return dict(x=x[mask],y=y[mask],z=z[mask],u=u[mask],end=np.array(ends)[mask],condition=np.array(conditions)[mask],task=2)
 return take(np.isin(u,train_ids)),take(np.isin(u,validation_ids))

def source(fold,seed,inner):
 p=task1_dir(fold,seed,inner)
 rec=read(p/'result.json')
 for name in ['weights.pt','scaler.json','target_scaler.json']:
  assert E.sha(p/name)==rec['files'][name]
 return p,read(p/'scaler.json'),read(p/'target_scaler.json')

def one_pair(fold,seed,inner,smoke=False):
 r=raw();a,b=ids(fold,inner);src,sc,ts=source(fold,seed,inner)
 group=ROOT/('smoke' if smoke else 'results')/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}';group.mkdir(parents=True,exist_ok=True)
 cp=group/'condition_scaler.json'
 if cp.exists():cond=read(cp);assert cond['training_engines']==sorted(a)
 else:cond=fit_condition(r,a);E.save(cp,cond)
 original={n:E.sha(src/n) for n in ['weights.pt','scaler.json','target_scaler.json']}
 provenance=dict(source=str(src.relative_to(REPO)),hashes=original,fold=fold,seed=seed,inner=inner,training_engines=sorted(a),validation_engines=sorted(b),official_test_used=False)
 E.save(group/'source.json',provenance);E.save(group/'frozen_input_scaler.json',sc);E.save(group/'target_scaler.json',ts)
 reference=None
 for arm in CFG['arms']:
  out=group/arm;out.mkdir(exist_ok=True);done=out/'complete.json'
  if done.exists():
   record=read(done)
   assert record['source_hashes']==original
   for n,h in record['files'].items():assert E.sha(out/n)==h
   print('SKIP',fold,seed,inner,arm,flush=True);continue
  tr,va=dataset(r,a,b,arm,sc,ts,cond)
  if reference is None:reference=(tr,va)
  else:
   for old,new in zip(reference,(tr,va)):
    for key in ['u','end','y','z','condition']:assert np.array_equal(old[key],new[key])
  E.seedall(seed);m=Model('cnn_self_attention_last');m.load_state_dict(torch.load(src/'weights.pt',weights_only=True),strict=True)
  initial_metrics=E.evaluate(m,va,ts)
  budget=2 if smoke else None
  if inner==0 and not smoke:
   epochs=[read(group.parent/f'inner_{i}'/arm/'fit.json')['best_epoch'] for i in [1,2,3]];budget=int(np.median(epochs));E.save(out/'epoch_selection.json',dict(inner_best_epochs=epochs,median=budget))
  E.save(out/'input_audit.json',dict(arm=arm,train_max_abs=float(abs(tr['x']).max()),validation_max_abs=float(abs(va['x']).max()),train_abs_p99=float(np.quantile(abs(tr['x']),.99)),validation_abs_p99=float(np.quantile(abs(va['x']),.99)),train_windows=len(tr['u']),validation_windows=len(va['u']),training_engines=sorted(a),validation_engines=sorted(b),initial_validation=initial_metrics,condition_fit_engines=cond['training_engines'],source_hashes=original))
  E.fit(m,tr,[va],ts,sc,'CL01_finetuning',seed,2,out,None,None,budget=budget)
  # Always reload saved selected weights before computing reported metrics.
  m.load_state_dict(torch.load(out/'weights.pt',weights_only=True));metrics={}
  for name,d in [('train',tr),('validation' if inner else 'outer',va)]:
   pred=E.predict(m,d['x'],ts);metrics[name]=E.scores(d['y'],pred,d['u'])
   pd.DataFrame(dict(unit=d['u'],end_cycle=d['end'],condition=d['condition'],rul=d['y'],prediction=pred)).to_csv(out/f'{name}_predictions.csv.gz',index=False)
  E.save(out/'metrics.json',metrics)
  assert original=={n:E.sha(src/n) for n in original}
  files={str(p.relative_to(out)):E.sha(p) for p in out.iterdir() if p.is_file() and p.name!='complete.json'}
  E.save(done,dict(passed=True,source_hashes=original,files=files))
  print('COMPLETE',fold,seed,inner,arm,metrics,flush=True)

def run(worker,smoke=False):
 # Both worker arguments use the same output directory in smoke mode.
 lock=ROOT/f'.worker_{0 if smoke else worker}.lock'
 with process_lock(lock):
  if smoke:one_pair(1,101,1,True);return
  for index,(fold,seed) in enumerate((f,s) for f in range(1,6) for s in CFG['seeds']):
   if index%2!=worker:continue
   for inner in [1,2,3,0]:one_pair(fold,seed,inner)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',type=int,choices=[0,1],default=0);p.add_argument('--smoke',action='store_true');args=p.parse_args();run(args.worker,args.smoke)
