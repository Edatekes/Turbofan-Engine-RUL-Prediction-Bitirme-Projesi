"""Yeni GRU: inner 3-fold selection, train stride 5, median-epoch 80-engine refit."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,copy,json,random,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from common import save,digest,weights,scores,predict,CANDIDATES,SEEDS
from model import GRURegressor,optimizer_groups
from paths import ROOT, EDA, result_dir
from fd001_model_data import prepare_experiment
from fd001_preprocessing import FEATURES
from data_loader import load_data,DEFAULT_DATA_DIR

OUT=result_dir('fd001')
CFG=dict(family='gru',layers=1,bidirectional=False,window=40,target_cap=125,train_stride=5,evaluation_stride=1,batch_size=128,
         learning_rate=.001,max_epochs=100,patience=12,min_delta=.05,gradient_clip=1,
         seeds=SEEDS,candidates=CANDIDATES,refit='median best epoch of winning candidate; fresh 80-engine fit')

def train_mask(meta,engines):
    """Every fifth eligible endpoint, independently anchored at cycle40 per motor."""
    return (meta.unit_number.isin(engines)&((meta.end_cycle-40)%5==0)).to_numpy()

def prepare():
    x,meta,manifest=prepare_experiment()
    protocol=dict(config=CFG,folds=manifest['folds'],source_sha256=manifest['source_sha256'],features=FEATURES,
                  outer_manifest_sha256=digest(EDA/'results/fd001_folds.json'),official_test_used=False,
                  source_hashes={n:digest(ROOT/'src'/n) for n in ['train_fd001.py','model.py','common.py','paths.py']})
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protocol changed; cached training forbidden'
    else:save(path,protocol)
    return x,meta,manifest['folds']

def scaled(raw,x,engines,folder):
    rows=raw.loc[raw.unit_number.isin(engines),FEATURES].to_numpy()
    scaler=StandardScaler().fit(rows)
    save(folder/'scaler.json',dict(fitted_engines=engines,fitted_rows=len(rows),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),variance=scaler.var_.tolist()))
    return scaler.transform(x.reshape(-1,14)).reshape(x.shape).astype(np.float32)

def fit(recipe,seed,x,y,units,tr,va,folder,epochs=None):
    done=folder/'result.json'
    if done.exists():
        r=json.loads(done.read_text())
        for n,h in r['files'].items():assert digest(folder/n)==h
        return r
    folder.mkdir(parents=True,exist_ok=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=GRURegressor(14,recipe)
    optimizer=torch.optim.AdamW(optimizer_groups(model,recipe['weight_decay']),lr=.001,betas=(.9,.999),eps=1e-8)
    ds=torch.utils.data.TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr]/125),torch.from_numpy(weights(units[tr])))
    loader=torch.utils.data.DataLoader(ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
    best=anchor=float('inf');waiting=0;best_epoch=0;best_steps=0;state=None;steps=0;history=[];start=time.monotonic()
    for epoch in range(1,(epochs if epochs is not None else 100)+1):
        model.train()
        for xb,yb,wb in loader:
            optimizer.zero_grad(set_to_none=True);loss=(wb*(model(xb)-yb).square()).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step();steps+=1
        train=scores(y[tr],predict(model,x[tr]),units[tr])['engine_rmse']
        row=dict(epoch=epoch,optimizer_steps=steps,training_rmse=train)
        if va is not None:
            val=scores(y[va],predict(model,x[va]),units[va])['engine_rmse'];row['validation_rmse']=val
            if not np.isfinite(val):raise ValueError('Nonfinite validation score')
            if val<best:best=val;best_epoch=epoch;best_steps=steps;state=copy.deepcopy(model.state_dict())
            if anchor-val>=.05:anchor=val;waiting=0
            else:waiting+=1
        history.append(row)
        if va is not None and waiting>=12:break
    if va is None:state=model.state_dict();best_epoch=epoch;best_steps=steps
    torch.save(state,folder/'weights.pt');pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    r=dict(recipe=recipe,seed=seed,best_epoch=best_epoch,epochs_run=epoch,optimizer_steps=steps,
           checkpoint_steps=best_steps,training_windows=int(tr.sum()),training_engines=sorted(np.unique(units[tr]).tolist()),
           inner_rmse=best if va is not None else None,seconds=time.monotonic()-start,
           files={n:digest(folder/n) for n in ['weights.pt','history.csv']})
    save(done,r);return r

def select_candidate(candidate_results):
    records=[]
    for ci,results in enumerate(candidate_results,1):
        assert len(results)==3
        records.append(dict(candidate=ci,mean_inner_rmse=float(np.mean([r['inner_rmse'] for r in results])),
                            inner_best_epochs=[r['best_epoch'] for r in results]))
    winner=min(records,key=lambda r:(r['mean_inner_rmse'],r['candidate']))
    return records,winner,int(np.median(winner['inner_best_epochs']))

def run_task(task):
    fold,seed=task;torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    x,meta,folds=prepare();split=folds[fold-1];units=meta.unit_number.to_numpy();y=meta.target.to_numpy(np.float32)
    raw=load_data(DEFAULT_DATA_DIR,subset='FD001',split='train',auto_download=False)
    base=OUT/f'seed_{seed}'/f'fold_{fold}';candidates=[[] for _ in CANDIDATES]
    for inner in split['inner_folds']:
        trids=inner['training_engines'];vaids=inner['validation_engines']
        assert not(set(trids)&set(vaids) or (set(trids)|set(vaids))&set(split['validation_engines']))
        assert set(trids)|set(vaids)==set(split['training_engines'])
        folder=base/f"inner_{inner['fold']}"
        xx=scaled(raw,x,trids,folder);tr=train_mask(meta,trids);va=np.isin(units,vaids)
        for ci,recipe in enumerate(CANDIDATES):
            r=fit(recipe,seed,xx,y,units,tr,va,folder/f'candidate_{ci+1}');candidates[ci].append(r)
            print(f'fold={fold} seed={seed} inner={inner["fold"]} candidate={ci+1}/8 RMSE={r["inner_rmse"]:.4f}',flush=True)
    records,winner,epochs=select_candidate(candidates)
    save(base/'selection.json',dict(candidates=records,winner=winner,refit_epochs=epochs))
    folder=base/'refit';xx=scaled(raw,x,split['training_engines'],folder);tr=train_mask(meta,split['training_engines'])
    recipe=CANDIDATES[winner['candidate']-1]
    r=fit(recipe,seed,xx,y,units,tr,None,folder,epochs=epochs)
    assert r['epochs_run']==epochs
    model=GRURegressor(14,recipe);model.load_state_dict(torch.load(folder/'weights.pt',weights_only=True))
    te=np.isin(units,split['validation_engines']);p=predict(model,xx[te]);frame=meta.loc[te].copy()
    frame['prediction']=p;frame['seed']=seed;frame['fold']=fold;frame.to_csv(base/'predictions.csv',index=False)
    fulltrain=np.isin(units,split['training_engines'])
    save(base/'selected.json',dict(seed=seed,fold=fold,recipe=recipe,candidate=winner['candidate'],mean_inner_rmse=winner['mean_inner_rmse'],
        refit_epochs=epochs,inner_best_epochs=winner['inner_best_epochs'],refit_steps=r['optimizer_steps'],
        training_stride5=scores(y[tr],predict(model,xx[tr]),units[tr]),training_stride1=scores(y[fulltrain],predict(model,xx[fulltrain]),units[fulltrain]),
        evaluation=scores(y[te],p,units[te]),parameters=sum(p.numel() for p in model.parameters())))
    return fold,seed

def report():
    selected=[];frames=[]
    for seed in SEEDS:
        for fold in range(1,6):
            base=OUT/f'seed_{seed}'/f'fold_{fold}'
            selected.append(json.loads((base/'selected.json').read_text()));frames.append(pd.read_csv(base/'predictions.csv'))
    frame=pd.concat(frames,ignore_index=True)
    assert len(frame)==16731*5 and not frame.duplicated(['seed','unit_number','end_cycle']).any()
    frame.to_csv(OUT/'oof_predictions.csv',index=False)
    records=[dict(seed=int(seed),**scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit_number.to_numpy()),
        negative=int((g.prediction<0).sum()),above125=int((g.prediction>125).sum())) for seed,g in frame.groupby('seed')]
    table=pd.DataFrame(records);table.to_csv(OUT/'seed_scores.csv',index=False)
    save(OUT/'summary.json',dict(metrics={k:dict(mean=float(table[k].mean()),seed_std=float(table[k].std(ddof=1))) for k in ['engine_rmse','engine_mae','window_rmse','window_mae']},inner_fits=600,refits=25,official_test_used=False))
    save(OUT/'selected_models.json',selected);print(table.to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    prepare()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run_task,[(f,s) for s in SEEDS for f in range(1,6)]))
    report()
