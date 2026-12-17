"""CPU nested-CV training with verified epoch-boundary recovery."""
import json, os, time, shutil, socket, uuid
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from common import *
from model import Model, optimizer
ARCHS=['lstm_self_attention_pooling']

SEEDS=[101,211,307,1001,2030]
LRS=[.003,.0001]
CANDIDATES=[dict(architecture=a,lr=lr,id=f'{a}__lr_{lr:g}') for a in ARCHS for lr in LRS]
CONFIG=dict(name='fd004_lstm_self_attention_pooling',subset='FD004',seeds=SEEDS,candidates=CANDIDATES,
    sensors=SENSORS,window=40,rul_cap=125,train_stride=5,validation_stride=5,outer_stride=5,
    lstm_hidden_sizes=[16,32,16],bidirectional=False,inter_layer_dropout=0.,
    head='Dense16 ReLU Dropout0.2 Linear1',attention_heads=2,attention_dropout=0.,
    attention='time-axis MHA, residual then LayerNorm; no mask, no added position encoding',
    pooling='Linear16->1 score; softmax over40 time steps; weighted sum',
    batch_size=256,max_epochs=100,patience=6,min_delta=.05,
    optimizer='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=.001,
    decay_scope='parameters with ndim>=2; biases and LayerNorm weights no decay',
    gradient_clip=1.,scheduler=None,loss='motor-balanced MSE in standardized target units',
    target_transform='cap125 then motor-balanced training-window population mean/std',
    sensor_transform='6-condition K-Means and condition-wise z-score fit on training engines only',
    metric='sqrt(mean_engine(mean_window(squared error))) in RUL cycles',
    output='linear; inverse target standardization; no clipping',
    outer_folds=5,inner_folds=3,refit='199 or 200 outer training engines, according to fold; median of 3 selected best epochs; new scaler/model',
    selection='each architecture independently: lowest mean of 3 best validation RMSE; ties LR order',
    official_test_used=False,device='cpu',threads=2)
NUMERICAL={'Nonfinite MSE','Nonfinite gradient','Nonfinite prediction'}


def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def checkpoint(p,obj,backup=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    if backup and p.exists(): os.replace(p,p.with_name(p.name+'.previous'))
    os.replace(tmp,p)


def read_resume(path):
    for p in [path/'resume.pt',path/'resume.pt.previous']:
        if p.exists():
            try:return torch.load(p,map_location='cpu',weights_only=False)
            except Exception as exc:print(f'Checkpoint okunamadı: {p.name}: {exc}',flush=True)
    if any(path.glob('resume.pt*')): raise RuntimeError('No readable checkpoint; preserve files for inspection.')
    return None


class RunLock:
    """Atomic directory lock, also visible from another Drive-mounted session.
    Never auto-steal a stale lock: user must stop old runtime then unlock explicitly.
    """
    def __init__(self,out):self.path=Path(out)/'.run_lock';self.token=str(uuid.uuid4())
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        try:self.path.mkdir()
        except FileExistsError:raise RuntimeError(f'Aktif veya kesilmiş oturum kilidi var: {self.path}. README kurtarma adımını uygulayın; ikinci eğitim başlatılmadı.')
        self.owner=dict(token=self.token,pid=os.getpid(),host=socket.gethostname(),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        self.ping('starting');return self
    def ping(self,stage):
        save(self.path/'owner.json',dict(**self.owner,stage=stage,heartbeat_unix=time.time()))
    def __exit__(self,*args):
        if self.path.exists() and json.loads((self.path/'owner.json').read_text())['token']==self.token:
            shutil.rmtree(self.path)


def target_stats(y,units):
    w=weights(units).astype(np.float64);y=np.asarray(y,dtype=np.float64)
    mean=float(np.average(y,weights=w));var=float(np.average((y-mean)**2,weights=w))
    return dict(mean=mean,scale=float(np.sqrt(var)) if var>0 else 1.,variance=var,
                weighting='equal total mass for each training engine',population_variance=True)


class EarlyStop:
    def __init__(self): self.best=float('inf');self.best_epoch=0;self.anchor=float('inf');self.waiting=0
    def observe(self,value,epoch):
        better=value<self.best
        if better:self.best=value;self.best_epoch=epoch
        if self.anchor-value>=CONFIG['min_delta']:self.anchor=value;self.waiting=0
        else:self.waiting+=1
        return better
    @property
    def stop(self):return self.waiting>=CONFIG['patience']


def validate_package():
    manifest=ROOT/'package_manifest.json'
    for f,h in json.loads(manifest.read_text())['files'].items():
        assert digest(ROOT/f)==h,f'Paket dosyası değişmiş: {f}'
    return digest(manifest)


def setup(out,device):
    raw,x,meta,folds=load_data();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    protocol=dict(config=CONFIG,package_sha256=validate_package(),environment=environment(device),
                  source_sha256=digest(data_path()),folds_sha256=digest(ROOT/'config/folds.json'),
                  evaluation_windows=len(meta),original_manifest_stride=5,
                  actual_endpoint_rule='40,45,50,... <= engine length; no forced final point')
    p=out/'protocol.json'
    if p.exists():
        recorded = json.loads(p.read_text())
        manifest = json.loads((ROOT/'package_manifest.json').read_text())
        if recorded['package_sha256'] == manifest['pre_centroid_check_sha256']:
            protocol['package_sha256'] = recorded['package_sha256']
        assert recorded == protocol,('Protokol veya kütüphane sürümü değişti. Eski kayıtları silmeyin. '
            'Önceki ortam sürümlerini kurun veya yeni sonuç klasörü kullanın.')
    else: save(p,protocol)
    save(out/'model_architecture.json',{a:dict(parameters=sum(p.numel() for p in Model(a).parameters()),
        input=[40,17],lstm_output=[40,16],readout_features=16,
        architecture=a) for a in ARCHS})
    save(out/'optimizer_config.json',{k:CONFIG[k] for k in ['optimizer','betas','eps','weight_decay','decay_scope','gradient_clip','scheduler']})
    return raw,x,meta,folds


def fit(c,seed,x,meta,trids,valids,path,device,budget=None,interrupt_after=None,heartbeat=None):
    budget=CONFIG['max_epochs'] if budget is None else budget
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    identity=dict(candidate=c,seed=seed,training_engines=sorted(trids),validation_engines=sorted(valids or []),budget=budget)
    if (path/'result.json').exists():
        r=json.loads((path/'result.json').read_text());assert r['identity']==identity
        for f,h in r['files'].items():assert digest(path/f)==h,f'Corrupt completed record: {path/f}'
        print(f'SKIP tamamlanmış: {path.relative_to(path.parents[3])}',flush=True);return r
    units=meta.unit_number.to_numpy();y=meta.target.to_numpy(np.float32)
    tr=np.isin(units,trids);va=None if valids is None else np.isin(units,valids)
    assert not (va is not None and np.any(tr&va))
    w=weights(units[tr]);ts=target_stats(y[tr],units[tr])
    ts.update(fitted_engines=sorted(trids),fitted_windows=int(tr.sum()))
    save(path/'target_scaler.json',ts)
    save(path/'loss_weights.json',dict(training_windows=int(tr.sum()),engines=len(trids),
        per_engine={str(u):dict(count=int(sum(units[tr]==u)),weight=float(w[units[tr]==u][0])) for u in trids}))
    yy=((y-ts['mean'])/ts['scale']).astype(np.float32)
    seed_all(seed);model=Model(c['architecture']).to(device);initial=state_hash(cpu_state(model))
    opt=optimizer(model,c['lr']);gen=torch.Generator().manual_seed(seed)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(yy[tr]),torch.from_numpy(w)),
        batch_size=CONFIG['batch_size'],shuffle=True,generator=gen,num_workers=0)
    early=EarlyStop();history=[];steps=0;elapsed=0.;best_state=None
    r=read_resume(path)
    if r is not None:
        assert r['identity']==identity and r['target_scaler']==ts
        model.load_state_dict(r['model']);opt.load_state_dict(r['optimizer']);optimizer_to(opt,device)
        early.__dict__.update(r['early']);history=r['history'];steps=r['steps'];elapsed=r['seconds'];best_state=r['best_state']
        restore_rng(r['rng'],gen)
        print(f'RESUME {c["id"]}: {len(history)} epoch tamam; sıradaki {len(history)+1}',flush=True)
    start=time.monotonic()
    def persist():
        checkpoint(path/'resume.pt',dict(identity=identity,target_scaler=ts,model=cpu_state(model),optimizer=opt.state_dict(),
            early=early.__dict__.copy(),history=history,steps=steps,seconds=elapsed+time.monotonic()-start,
            best_state=best_state,rng=rng_state(gen)),backup=True)
    if r is None:persist()
    for epoch in range(len(history)+1,budget+1):
        if va is not None and early.stop:break
        model.train();loss_sum=0.;n=0
        for xb,yb,wb in loader:
            xb,yb,wb=xb.to(device),yb.to(device),wb.to(device)
            opt.zero_grad(set_to_none=True);loss=balanced_loss(model(xb),yb,wb)
            if not torch.isfinite(loss):raise ValueError('Nonfinite MSE')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();steps+=1
            loss_sum+=float(loss.detach())*len(xb);n+=len(xb)
        train=scores(y[tr],predict(model,x[tr],device)*ts['scale']+ts['mean'],units[tr])
        row=dict(epoch=epoch,learning_rate=c['lr'],steps=steps,optimization_mse=loss_sum/n,training_rmse=train['engine_rmse'])
        if va is not None:
            value=scores(y[va],predict(model,x[va],device)*ts['scale']+ts['mean'],units[va])['engine_rmse']
            if early.observe(value,epoch):best_state=cpu_state(model)
            row.update(validation_rmse=value,gap=value-train['engine_rmse'],patience_count=early.waiting)
        history.append(row);persist()
        pd.DataFrame(history).to_csv(path/'history.csv',index=False)
        msg=f'{c["id"]} seed={seed} epoch={epoch}/{budget} train={row["training_rmse"]:.3f}'
        if va is not None:msg+=f' val={value:.3f} best={early.best:.3f} patience={early.waiting}/6'
        print(msg,flush=True)
        if heartbeat:heartbeat(msg)
        if interrupt_after and len(history)==interrupt_after:return None
    if va is None:best_state=cpu_state(model)
    model.load_state_dict(best_state);checkpoint(path/'weights.pt',best_state)
    pd.DataFrame(history).to_csv(path/'history.csv',index=False)
    metrics={'training':scores(y[tr],predict(model,x[tr],device)*ts['scale']+ts['mean'],units[tr])}
    if va is not None:metrics['validation']=scores(y[va],predict(model,x[va],device)*ts['scale']+ts['mean'],units[va])
    save(path/'checkpoint_metrics.json',metrics)
    result=dict(identity=identity,best_epoch=early.best_epoch if va is not None else len(history),epochs_run=len(history),
        stopped_early=va is not None and early.stop,steps=steps,initial_state_sha256=initial,
        inner_rmse=early.best if va is not None else None,seconds=elapsed+time.monotonic()-start,
        files={f:digest(path/f) for f in ['weights.pt','history.csv','checkpoint_metrics.json','loss_weights.json','scaler.json','target_scaler.json'] if (path/f).exists()})
    save(path/'result.json',result)
    for f in ['resume.pt','resume.pt.previous']:(path/f).unlink(missing_ok=True)
    return result


def base(out,seed,fold,c):return Path(out)/f'seed_{seed}'/f'fold_{fold}'/c['id']


def selection(out,folds):
    rows=[];chosen=[]
    for seed in SEEDS:
        for f in folds['folds']:
            for a in ARCHS:
                group=[]
                for c in [v for v in CANDIDATES if v['architecture']==a]:
                    results=[];failed=[]
                    for i in f['inner_folds']:
                        p=base(out,seed,f['fold'],c)/f'inner_{i["fold"]}'
                        if (p/'failure.json').exists():failed.append(i['fold'])
                        else:results.append(json.loads((p/'result.json').read_text()))
                    group.append(dict(seed=seed,fold=f['fold'],**c,valid=not failed,failed_folds=failed,
                        mean_inner_rmse=None if failed else float(np.mean([v['inner_rmse'] for v in results])),
                        best_epochs=[v['best_epoch'] for v in results],
                        refit_epochs=None if failed else int(np.median([v['best_epoch'] for v in results]))))
                viable=[r for r in group if r['valid']]
                if not viable:raise RuntimeError(f'İki LR da başarısız: {seed}/{f["fold"]}/{a}. Ayarlar otomatik değiştirilmedi.')
                win=min(viable,key=lambda r:r['mean_inner_rmse'])
                for r in group:r['selected']=r['id']==win['id']
                rows.extend(group);chosen.append(win)
    return rows,chosen


def run(out,device,lock):
    out=Path(out);raw,x,meta,folds=setup(out,device)
    g=json.loads((out/'preflight.json').read_text())
    manifest = json.loads((ROOT/'package_manifest.json').read_text())
    compatible = {validate_package(), manifest['pre_centroid_check_sha256']}
    assert g['passed'] and g['package_sha256'] in compatible and g['environment']==environment(device)
    total=len(SEEDS)*len(folds['folds'])*3*len(CANDIDATES);count=0
    for seed in SEEDS:
        for f in folds['folds']:
            for i in f['inner_folds']:
                xx,sc=scale(raw,x,i['training_engines'])
                for c in CANDIDATES:
                    p=base(out,seed,f['fold'],c)/f'inner_{i["fold"]}';count+=1
                    print(f'INNER {count}/{total} | seed={seed} outer={f["fold"]} inner={i["fold"]} {c["id"]}',flush=True)
                    if (p/'failure.json').exists():
                        fail=json.loads((p/'failure.json').read_text())
                        for name,h in fail['files'].items():assert digest(p/name)==h
                        print('SKIP recorded numerical failure',flush=True);continue
                    save(p/'scaler.json',sc)
                    try:fit(c,seed,xx,meta,i['training_engines'],i['validation_engines'],p,device,heartbeat=lock.ping)
                    except ValueError as exc:
                        if str(exc) not in NUMERICAL:raise
                        save(p/'failure.json',dict(reason=str(exc),candidate=c,
                            files={v.name:digest(v) for v in p.iterdir() if v.is_file() and not v.name.endswith('.tmp')}))
                    save(out/'progress.json',dict(stage='inner',finished=count,total=total,current=str(p),updated_unix=time.time()))
    rows,chosen=selection(out,folds)
    # Freeze all three independent choices before observing any outer score.
    save(out/'selected_models.json',chosen);save(out/'candidate_selection.json',rows)
    pd.DataFrame(rows).to_csv(out/'candidate_selection.csv',index=False)
    units=meta.unit_number.to_numpy()
    for j,r in enumerate(chosen,1):
        c={k:r[k] for k in ['id','architecture','lr']};f=folds['folds'][r['fold']-1]
        p=base(out,r['seed'],r['fold'],c)/'refit';xx,sc=scale(raw,x,f['training_engines']);save(p/'scaler.json',sc)
        print(f'REFIT {j}/{len(chosen)} {c["id"]} epoch budget={r["refit_epochs"]}',flush=True)
        fit(c,r['seed'],xx,meta,f['training_engines'],None,p,device,budget=r['refit_epochs'],heartbeat=lock.ping)
        ts=json.loads((p/'target_scaler.json').read_text());model=Model(c['architecture']).to(device)
        model.load_state_dict(torch.load(p/'weights.pt',map_location=device,weights_only=True))
        va=np.isin(units,f['validation_engines']);pred=predict(model,xx[va],device)*ts['scale']+ts['mean']
        df=attach_conditions(raw,meta.loc[va].copy(),sc);df['prediction']=pred
        for k in ['seed','fold','architecture','lr']:df[k]=r[k]
        df.to_csv(p/'outer_predictions.csv',index=False)
        save(p/'outer_metrics.json',scores(df.target.to_numpy(),pred,df.unit_number.to_numpy()))
        save(out/'progress.json',dict(stage='refit',finished=j,total=len(chosen),updated_unix=time.time()))
    save(out/'training_complete.json',dict(inner_attempts=total,
        successful_inner=len(list(out.glob('seed_*/fold_*/*/inner_*/result.json'))),
        failed_inner=len(list(out.glob('seed_*/fold_*/*/inner_*/failure.json'))),refits=len(chosen)))
