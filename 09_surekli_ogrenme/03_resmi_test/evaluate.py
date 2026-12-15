"""Official inference only: frozen outer checkpoints, no optimizer or training."""
import os,sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'01_temel_yontemler'
REPO=HERE.parents[1]
sys.path.insert(0,str(HERE.parent))
from dosya_kilidi import process_lock
from girdiler import portable_hashes, RAW
sys.path.insert(0,str(BASE/'src'))
from model import Model
METHODS=['CL01_finetuning','CL02_online_ewc','CL03_uniform_replay','CL04_ewc_uniform_replay','CL06_residual_priority_replay','CL07_forgetting_priority_replay']
SEEDS=[101,211,307,1001,2030]
SENSORS=[2,3,4,7,8,9,11,12,13,14,15,17,20,21]
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def source(t,kind):
 return RAW/f'{kind}_FD00{t}.txt'
def windows(raw,labels,sc,conditions):
 xs=[];rows=[]
 for unit in np.unique(raw[:,0]).astype(int):
  r=raw[raw[:,0]==unit];n=len(r)
  assert np.array_equal(r[:,1],np.arange(1,n+1))
  z=(r[:,np.array(SENSORS)+4]-sc['mean'])/sc['scale']
  ends=set(range(40,n+1,5))
  for end in sorted(ends|{n}):
   a=z[max(0,end-40):end];pad=40-len(a)
   if pad:a=np.concatenate([np.repeat(a[:1],pad,axis=0),a])
   xs.append(a);uncapped=float(labels[unit-1]+n-end)
   rows.append(dict(unit=unit,end_cycle=end,observed_cycles=n,raw_rul=uncapped,rul=min(125,uncapped),is_last=end==n,is_stride5=end in ends,left_padding=pad,condition=int(conditions[raw[:,0]==unit][end-1])))
 return torch.tensor(np.array(xs),dtype=torch.float32),pd.DataFrame(rows)
def score(d):
 g=d.assign(se=(d.prediction-d.rul)**2,ae=abs(d.prediction-d.rul)).groupby('unit')[['se','ae']].mean()
 return dict(rmse=float(np.sqrt(g.se.mean())),mae=float(g.ae.mean()),motors=len(g),windows=len(d))
def run(method):
 root=BASE if method in METHODS[:3] else HERE.parent/'02_birlesik_ve_oncelikli_replay'
 assert sha(BASE/'src/model.py')==sha(HERE.parent/'02_birlesik_ve_oncelikli_replay/src/model.py')
 for fold in range(1,6):
  conditions={};condition_audit={}
  for t in range(1,5):
   raw=np.loadtxt(source(t,'test'));labels=np.loadtxt(source(t,'RUL'))
   assert raw.shape[1]==26 and np.isfinite(raw).all() and np.isfinite(labels).all()
   assert np.array_equal(np.unique(raw[:,0]),np.arange(1,len(labels)+1))
   if t in (2,4):
    train=np.loadtxt(RAW/f'train_FD00{t}.txt')
    ids=read(root/f'config/FD00{t}_folds.json')['folds'][fold-1]['training_engines']
    ops=train[np.isin(train[:,0],ids),2:5];scop=StandardScaler().fit(ops)
    km=KMeans(n_clusters=6,n_init=20,random_state=42).fit(scop.transform(ops))
    centers=scop.inverse_transform(km.cluster_centers_);order=np.lexsort((centers[:,2],centers[:,1],centers[:,0]));mapping=np.empty(6,int);mapping[order]=np.arange(1,7)
    c=mapping[km.predict(scop.transform(raw[:,2:5]))]
    condition_audit[str(t)]=dict(training_engines=ids,ops_mean=scop.mean_.tolist(),ops_scale=scop.scale_.tolist(),centers_raw=centers.tolist(),label_map=mapping.tolist(),usage='reporting only; never model input normalization')
   else:c=np.ones(len(raw),int)
   conditions[t]=(raw,labels,c)
  save(HERE/'results'/method/f'fold_{fold}'/'condition_audit.json',condition_audit)
  for seed in SEEDS:
   chain=root/'results'/method/f'fold_{fold}'/f'seed_{seed}'/'inner_0';out=HERE/'results'/method/f'fold_{fold}'/f'seed_{seed}'
   complete=read(chain/'complete.json');assert complete['passed'] and complete['inner']==0
   paths=['scaler.json','target_scaler.json']+[f'task_{t}/state.pt' for t in range(1,5)]
   hashes={p:sha(chain/p) for p in paths}
   recorded=portable_hashes(complete['files'])
   if not all(hashes[p]==recorded[p] for p in paths):raise ValueError('Checkpoint veya ölçekleyici özeti değişti')
   if (out/'complete.json').exists():
    done=read(out/'complete.json')
    assert portable_hashes(done['source_hashes'])==hashes and all(sha(out/p)==h for p,h in portable_hashes(done['output_hashes']).items())
    print('SKIP',method,fold,seed,flush=True);continue
   out.mkdir(parents=True,exist_ok=True)
   sc=read(chain/'scaler.json');ts=read(chain/'target_scaler.json');datasets={t:windows(r,l,sc,c) for t,(r,l,c) in conditions.items()}
   metrics=[];cm=[]
   model=Model('cnn_self_attention_last').eval()
   for stage in range(1,5):
    state=torch.load(chain/f'task_{stage}/state.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True)
    for t in range(1,stage+1):
     x,meta=datasets[t];d=meta.copy()
     with torch.inference_mode(): pred=np.concatenate([model(b).numpy() for b in x.split(256)])*ts['scale']+ts['mean']
     assert np.isfinite(pred).all();d['prediction']=pred
     dest=out/f'FD00{t}';dest.mkdir(exist_ok=True)
     d.to_csv(dest/f'stage_{stage}.csv.gz',index=False,float_format='%.12g')
     for scope,mask in [('official_last',d.is_last),('stride5',d.is_stride5)]:
      sub=d[mask];key=dict(method=method,fold=fold,seed=seed,stage=stage,task=t,scope=scope)
      metrics.append(key|score(sub))
      if t in (2,4):
       for c,g in sub.groupby('condition'):cm.append(key|dict(condition=int(c))|score(g))
    print('DONE',method,'fold',fold,'seed',seed,'stage',stage,flush=True)
   pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
   pd.DataFrame(cm).to_csv(out/'condition_metrics.csv',index=False)
   assert hashes=={p:sha(chain/p) for p in paths}
   save(out/'complete.json',dict(passed=True,source_chain=chain.relative_to(REPO).as_posix(),source_hashes=hashes,output_hashes={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and p.name!='complete.json'}))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--method',choices=METHODS,required=True);args=parser.parse_args()
 lockdir=HERE/'locks';lockdir.mkdir(exist_ok=True)
 with process_lock(lockdir/(args.method+'.lock')):
  run(args.method)
