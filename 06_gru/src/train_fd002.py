import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,copy,json,random,time,fcntl,platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from model import GRURegressor,optimizer_groups
from paths import ROOT, result_dir
from fd002.pipeline import load_fd002,make_folds,ConditionPreprocessor,windows,SENSORS,U,T,FILE_SHA256
from common import save,digest,weights,scores,predict

OUT=result_dir('fd002')
CACHE=OUT/'cache'
FEATURES=[s for s in SENSORS if s not in ['sensor_1','sensor_5','sensor_18','sensor_19']]
SEEDS=[101,211,307,1001,2030]
CANDIDATES=[dict(width=w,dropout=p,weight_decay=d) for w in [16,32] for p in [.1,.3] for d in [1e-4,1e-3]]
CFG=dict(family='gru',layers=1,bidirectional=False,window=40,target_cap=125,target_divisor=125,
 train_stride=5,evaluation_stride=5,batch_size=128,learning_rate=.001,max_epochs=100,patience=12,min_delta=.05,
 gradient_clip=1,seeds=SEEDS,candidates=CANDIDATES,normalization='condition_zscore',
 refit='median best epoch of winning candidate; fresh208-engine fit',official_test_used=False)

def checkpoint(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)

def prepare():
    raw=load_fd002();folds=make_folds(raw)['folds']
    protocol=dict(config=CFG,features=FEATURES,folds=folds,source_sha256=FILE_SHA256['train_FD002.txt'],
      removed_sensors=[1,5,18,19],removal_basis='user-approved FD002 EDA; not independent full sensor-selection CV',
      source_hashes={n:digest(ROOT/'src'/n) for n in ['train_fd002.py','model.py','common.py','paths.py']})
    dest=OUT/'protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==protocol,'Protocol changed; refusing old training'
    else:save(dest,protocol)
    for fold in folds:
      for stage,split in [(f'inner_{i["fold"]}',i) for i in fold['inner_folds']]+[('refit',fold)]:
        p=OUT/'preprocessing'/f'fold_{fold["fold"]}'/stage;cache=CACHE/f'fold_{fold["fold"]}'/f'{stage}.npz'
        if (p/'cache.json').exists() and cache.exists():
            assert digest(cache)==json.loads((p/'cache.json').read_text())['sha256'];continue
        a=raw[raw[U].isin(split['training_engines'])].copy();b=raw[raw[U].isin(split['validation_engines'])].copy()
        processor=ConditionPreprocessor('condition_zscore').fit(a)
        if stage.startswith('inner'):assert not set(processor.engines)&set(fold['validation_engines'])
        xa,ma,sa=windows(processor.transform(a),FEATURES);xb,mb,sb=windows(processor.transform(b),FEATURES)
        assert not len(sa) and not len(sb)
        x=np.concatenate([xa,xb]);meta=pd.concat([ma,mb],ignore_index=True).rename(columns={'RUL_raw':'raw_RUL'})
        meta['training']=np.arange(len(meta))<len(ma);p.mkdir(parents=True,exist_ok=True);cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez(cache,x=x,y=meta.target.to_numpy(np.float32),units=meta[U].to_numpy(),tr=meta.training.to_numpy())
        meta.to_csv(p/'window_index.csv',index=False);save(p/'preprocessor.json',processor.state())
        save(p/'cache.json',dict(sha256=digest(cache),training_windows=len(ma),validation_windows=len(mb),
          training_engines=split['training_engines'],validation_engines=split['validation_engines']))
        print(f'PREPROCESS fold={fold["fold"]} {stage} training={len(ma)} validation={len(mb)}',flush=True)
    save(OUT/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,device='cpu',threads_per_worker=1))
    return folds

def load_cache(fold,stage):
    p=CACHE/f'fold_{fold}'/f'{stage}.npz'
    with np.load(p) as z:return tuple(z[k].copy() for k in ['x','y','units','tr'])

def fit(recipe,seed,x,y,units,tr,va,folder,epochs=None,interrupt_after=None):
    done=folder/'result.json'
    if done.exists():
        r=json.loads(done.read_text())
        for n,h in r['files'].items():assert digest(folder/n)==h
        assert r['recipe']==recipe and r['seed']==seed
        return r
    folder.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=GRURegressor(x.shape[-1],recipe)
    opt=torch.optim.AdamW(optimizer_groups(model,recipe['weight_decay']),lr=.001,betas=(.9,.999),eps=1e-8)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr]/125),torch.from_numpy(weights(units[tr])))
    gen=torch.Generator().manual_seed(seed)
    loader=torch.utils.data.DataLoader(ds,batch_size=128,shuffle=True,generator=gen)
    best=anchor=float('inf');waiting=0;best_epoch=0;best_steps=0;state=None;steps=0;history=[];elapsed=0.
    resume=folder/'resume.pt';budget=epochs if epochs is not None else CFG['max_epochs']
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=False)
        assert r['recipe']==recipe and r['seed']==seed and r['budget']==budget
        model.load_state_dict(r['model']);opt.load_state_dict(r['optimizer'])
        best,anchor,waiting,best_epoch,best_steps,state,steps,history,elapsed=[r[k] for k in ['best','anchor','waiting','best_epoch','best_steps','state','steps','history','elapsed']]
        random.setstate(r['random']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);gen.set_state(r['generator'])
    start=time.monotonic()
    for epoch in range(len(history)+1,budget+1):
        if va is not None and waiting>=12:break
        model.train()
        for xb,yb,wb in loader:
            opt.zero_grad(set_to_none=True);loss=(wb*(model(xb)-yb).square()).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step();steps+=1
        train=scores(y[tr],predict(model,x[tr]),units[tr])['engine_rmse']
        row=dict(epoch=epoch,optimizer_steps=steps,training_rmse=train)
        if va is not None:
            val=scores(y[va],predict(model,x[va]),units[va])['engine_rmse'];row['validation_rmse']=val
            if not np.isfinite(val):raise ValueError('Nonfinite validation score')
            if val<best:best=val;best_epoch=epoch;best_steps=steps;state=copy.deepcopy(model.state_dict())
            if anchor-val>=.05:anchor=val;waiting=0
            else:waiting+=1
        history.append(row)
        checkpoint(resume,dict(recipe=recipe,seed=seed,budget=budget,model=model.state_dict(),optimizer=opt.state_dict(),
          best=best,anchor=anchor,waiting=waiting,best_epoch=best_epoch,best_steps=best_steps,state=state,steps=steps,history=history,
          elapsed=elapsed+time.monotonic()-start,random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),generator=gen.get_state()))
        if epoch%10==0:print(f'{folder.relative_to(OUT) if folder.is_relative_to(OUT) else folder.name} epoch={epoch} train={train:.3f} val={row.get("validation_rmse",0):.3f}',flush=True)
        if interrupt_after and len(history)==interrupt_after:return None
        if va is not None and waiting>=12:break
    if va is None:state=model.state_dict();best_epoch=len(history);best_steps=steps
    checkpoint(folder/'weights.pt',state);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    r=dict(recipe=recipe,seed=seed,best_epoch=best_epoch,epochs_run=len(history),optimizer_steps=steps,
      checkpoint_steps=best_steps,training_windows=int(tr.sum()),training_engines=sorted(np.unique(units[tr]).tolist()),
      validation_engines=[] if va is None else sorted(np.unique(units[va]).tolist()),
      inner_rmse=best if va is not None else None,seconds=elapsed+time.monotonic()-start,
      files={n:digest(folder/n) for n in ['weights.pt','history.csv']})
    save(done,r);resume.unlink(missing_ok=True);return r

def select_candidate(candidate_results):
    records=[]
    for ci,results in enumerate(candidate_results,1):
        assert len(results)==3
        records.append(dict(candidate=ci,mean_inner_rmse=float(np.mean([r['inner_rmse'] for r in results])),inner_best_epochs=[r['best_epoch'] for r in results]))
    winner=min(records,key=lambda r:(r['mean_inner_rmse'],r['candidate']))
    return records,winner,int(np.median(winner['inner_best_epochs']))

def run_inner(task):
    fold,seed=task;torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    base=OUT/f'seed_{seed}'/f'fold_{fold}';candidates=[[] for _ in CANDIDATES]
    for inner in range(1,4):
        x,y,units,tr=load_cache(fold,f'inner_{inner}');va=~tr
        for ci,recipe in enumerate(CANDIDATES,1):
            r=fit(recipe,seed,x,y,units,tr,va,base/f'inner_{inner}'/f'candidate_{ci}');candidates[ci-1].append(r)
            print(f'INNER DONE fold={fold} seed={seed} inner={inner} candidate={ci} RMSE={r["inner_rmse"]:.4f}',flush=True)
    records,winner,epochs=select_candidate(candidates)
    save(base/'selection.json',dict(candidates=records,winner=winner,refit_epochs=epochs))
    return fold,seed

def run_refit(task):
    fold,seed=task;torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    base=OUT/f'seed_{seed}'/f'fold_{fold}';selection=json.loads((base/'selection.json').read_text())
    ci=selection['winner']['candidate'];recipe=CANDIDATES[ci-1];epochs=selection['refit_epochs']
    x,y,units,tr=load_cache(fold,'refit');te=~tr
    r=fit(recipe,seed,x,y,units,tr,None,base/'refit',epochs=epochs)
    model=GRURegressor(len(FEATURES),recipe);model.load_state_dict(torch.load(base/'refit/weights.pt',weights_only=True))
    p=predict(model,x[te]);meta=pd.read_csv(OUT/'preprocessing'/f'fold_{fold}'/'refit/window_index.csv')
    frame=meta.loc[te].copy();frame['prediction']=p;frame['seed']=seed;frame['fold']=fold;frame.to_csv(base/'predictions.csv',index=False)
    save(base/'selected.json',dict(seed=seed,fold=fold,recipe=recipe,candidate=ci,mean_inner_rmse=selection['winner']['mean_inner_rmse'],
      refit_epochs=epochs,inner_best_epochs=selection['winner']['inner_best_epochs'],refit_steps=r['optimizer_steps'],
      training_stride5=scores(y[tr],predict(model,x[tr]),units[tr]),evaluation=scores(y[te],p,units[te]),parameters=sum(p.numel() for p in model.parameters())))
    print(f'REFIT DONE fold={fold} seed={seed}',flush=True)

def summarize():
    selected=[];frames=[]
    for seed in SEEDS:
      for fold in range(1,6):
        base=OUT/f'seed_{seed}'/f'fold_{fold}';selected.append(json.loads((base/'selected.json').read_text()));frames.append(pd.read_csv(base/'predictions.csv'))
    frame=pd.concat(frames,ignore_index=True)
    assert len(frame)==8818*5 and not frame.duplicated(['seed',U,'end_cycle']).any()
    frame.to_csv(OUT/'oof_predictions.csv',index=False)
    table=pd.DataFrame([dict(seed=int(seed),**scores(g.target.to_numpy(),g.prediction.to_numpy(),g[U].to_numpy()),
      negative=int((g.prediction<0).sum()),above125=int((g.prediction>125).sum())) for seed,g in frame.groupby('seed')])
    table.to_csv(OUT/'seed_scores.csv',index=False)
    save(OUT/'selected_models.json',selected)
    save(OUT/'summary.json',dict(metrics={k:dict(mean=float(table[k].mean()),seed_std=float(table[k].std(ddof=1))) for k in ['engine_rmse','engine_mae','window_rmse','window_mae']},inner_fits=600,refits=25,official_test_used=False))
    print(table.to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare();tasks=[(f,s) for s in SEEDS for f in range(1,6)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run_inner,tasks))
        save(OUT/'inner_selection_complete.json',dict(selections=25,outer_evaluation_started=False))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run_refit,tasks))
        summarize()
if __name__=='__main__':main()
