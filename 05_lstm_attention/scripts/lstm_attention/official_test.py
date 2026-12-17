"""Direct official-test inference from existing outer-refit checkpoints. No training."""
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/lstm-test-mpl')
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
REPO=Path(__file__).resolve().parents[2]
ARCHS=['lstm_flatten','lstm_self_attention_flatten','lstm_self_attention_pooling','lstm_self_attention_last']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def windows(raw,labels,values,conditions):
    xs=[];rows=[]
    for u in range(1,len(labels)+1):
        idx=raw[:,0]==u;g=raw[idx];v=values[idx];c=conditions[idx];n=len(g)
        assert n and np.array_equal(g[:,1],np.arange(1,n+1))
        ends=list(range(40,n+1,5))
        for end in sorted(set(ends+[n])):
            z=v[max(0,end-40):end];pad=40-len(z)
            if pad:z=np.concatenate([np.repeat(z[:1],pad,axis=0),z])
            cw=c[max(0,end-40):end];truth=float(labels[u-1]+n-end)
            xs.append(z);rows.append(dict(unit_number=u,end_cycle=end,raw_RUL=truth,target=min(125.,truth),
                is_stride5=end in ends,is_final=end==n,left_padding=pad,condition=int(c[end-1]),
                last_step_transition=bool(end>1 and c[end-1]!=c[end-2]),window_transition_count=int(np.sum(cw[1:]!=cw[:-1]))))
    return np.stack(xs),pd.DataFrame(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['fd001','fd002','fd004'],required=True);ap.add_argument('--architecture',choices=ARCHS,required=True);ap.add_argument('--out',type=Path,help='Test sonuçlarının yazılacağı klasör');ap.add_argument('--training-dir',type=Path,help='Tamamlanmış eğitimin sonuç klasörü');a=ap.parse_args()
    dest = (a.out or REPO / "runs" / "test" / a.dataset / a.architecture).resolve()
    if dest.is_relative_to(REPO.parent) and not dest.is_relative_to(REPO / "runs"):
        ap.error("Depo içindeki test çıktıları yalnızca bu modelin runs/ klasörüne yazılabilir.")
    package=REPO/'experiments'/a.dataset/'lstm_attention_163216'/a.architecture
    out=a.training_dir or REPO/'results'/a.dataset/'lstm_attention_163216'/a.architecture
    sys.path.insert(0,str(package/'src'))
    import experiment as e
    from model import Model
    device=e.configure('cpu')
    e.validate_package()
    protocol=json.loads((out/'protocol.json').read_text())
    assert protocol['config']==e.CONFIG==json.loads((package/'config/experiment.json').read_text())
    manifest = json.loads((package/'package_manifest.json').read_bytes())
    accepted = {manifest['pre_report_package_sha256'], manifest['previous_package_sha256'],
                digest(package/'provenance/original_package_manifest.json'), digest(package/'package_manifest.json')}
    if 'pre_centroid_check_sha256' in manifest:
        accepted.add(manifest['pre_centroid_check_sha256'])
    assert protocol['package_sha256'] in accepted
    assert protocol['source_sha256']==digest(e.data_path())
    assert protocol['folds_sha256']==digest(next((package/'config').glob('*folds.json')))
    expected=[2,3,4,7,8,9,11,12,13,14,15,17,20,21] if a.dataset=='fd001' else [2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21]
    assert e.SENSORS==e.CONFIG['sensors']==expected
    shape=json.loads((package/'config/model_shapes.json').read_text())[a.architecture]
    assert shape['input']==[40,len(expected)] and shape['parameters']==sum(p.numel() for p in Model(a.architecture).parameters())
    assert json.loads((out/'verification.json').read_text())['passed']
    data=e.data_path().parent
    paths=[data/f'test_{a.dataset.upper()}.txt',data/f'RUL_{a.dataset.upper()}.txt']
    checksums=json.loads((REPO.parent/'01_veri_yukleme/cmapss/cmapss_checksums.json').read_text())
    for path in paths:assert digest(path)==checksums[path.name]
    manifest_path=package.parent/'input_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text());assert manifest['dataset']==a.dataset.upper()
        for p in paths:assert digest(p)==manifest['files'][p.name],p
    raw=np.loadtxt(paths[0]);labels=np.loadtxt(paths[1]);n={'fd001':100,'fd002':259,'fd004':248}[a.dataset]
    assert raw.shape==({'fd001':13096,'fd002':33991,'fd004':41214}[a.dataset],26) and labels.shape==(n,)
    assert np.isfinite(raw).all() and np.isfinite(labels).all() and (labels>=0).all()
    assert np.array_equal(np.unique(raw[:,0]),np.arange(1,n+1))
    dest.mkdir(parents=True,exist_ok=True)
    frames=[];metrics=[];provenance=[];conds=[]
    selected=json.loads((out/'selected_models.json').read_text());assert len(selected)==25
    with e.RunLock(dest):
      for recipe in selected:
        candidate={k:recipe[k] for k in ['id','architecture','lr']};p=e.base(out,recipe['seed'],recipe['fold'],candidate)/'refit'
        rec=json.loads((p/'result.json').read_text())
        for name,h in rec['files'].items():assert digest(p/name)==h
        sc=json.loads((p/'scaler.json').read_text());ts=json.loads((p/'target_scaler.json').read_text())
        assert sc['fitted_engines']==ts['fitted_engines']==rec['identity']['training_engines']
        if a.dataset!='fd001':
            from condition_preprocessing import ConditionPreprocessor
            norm=ConditionPreprocessor.from_state(sc).transform(e.raw_frame(raw));values=norm[[f'sensor_{s}' for s in e.SENSORS]].to_numpy(np.float32);conditions=norm.condition.to_numpy()
        else:
            values=((raw[:,np.array(e.SENSORS)+4]-np.array(sc['mean']))/np.array(sc['scale'])).astype(np.float32);conditions=np.zeros(len(raw),int)
        x,df=windows(raw,labels,values,conditions)
        model=Model(a.architecture).to(device);model.load_state_dict(torch.load(p/'weights.pt',weights_only=True,map_location=device))
        before=digest(p/'weights.pt');df['prediction']=e.predict(model,x,device)*ts['scale']+ts['mean'];assert before==digest(p/'weights.pt')
        for k in ['seed','fold']:df[k]=recipe[k]
        frames.append(df)
        for scope,mask in [('official_last',df.is_final),('stride5',df.is_stride5)]:
            q=df[mask];assert not q.duplicated(['unit_number','end_cycle']).any()
            metrics.append(dict(seed=recipe['seed'],fold=recipe['fold'],scope=scope,motors=q.unit_number.nunique(),windows=len(q),**e.scores(q.target.to_numpy(),q.prediction.to_numpy(),q.unit_number.to_numpy())))
            if a.dataset!='fd001':
                for cond,g in q.groupby('condition'):
                    conds.append(dict(seed=recipe['seed'],fold=recipe['fold'],scope=scope,condition=int(cond),motors=g.unit_number.nunique(),windows=len(g),**e.scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit_number.to_numpy())))
        assert len(df[df.is_final])==n
        assert np.array_equal(df.loc[df.is_final,'raw_RUL'],labels)
        provenance.append(dict(seed=recipe['seed'],fold=recipe['fold'],checkpoint=str(p.relative_to(out)),sha256=before,scaler_sha256=digest(p/'scaler.json'),target_scaler_sha256=digest(p/'target_scaler.json'),centers_raw=sc.get('centers_raw'),settings_scale=sc.get('settings_scale')))
        print(a.dataset,a.architecture,'test',recipe['seed'],recipe['fold'],flush=True)
      pred=pd.concat(frames,ignore_index=True);pred.to_csv(dest/'predictions.csv',index=False)
      table=pd.DataFrame(metrics);table.to_csv(dest/'model_scores.csv',index=False)
      cols=['engine_rmse','engine_mae','window_rmse','window_mae']
      seed=table.groupby(['scope','seed'])[cols].mean().reset_index();seed.to_csv(dest/'seed_scores.csv',index=False)
      summary=seed.groupby('scope').agg(rmse_mean=('engine_rmse','mean'),rmse_std=('engine_rmse','std'),mae_mean=('engine_mae','mean'),mae_std=('engine_mae','std')).reset_index();summary.to_csv(dest/'summary.csv',index=False)
      if conds:
        from scipy.optimize import linear_sum_assignment
        ref=np.array(provenance[0]['centers_raw']);scale=np.array(provenance[0]['settings_scale'])
        for r in provenance:
            costs=np.linalg.norm((np.array(r['centers_raw'])[:,None]-ref[None,:])/scale,axis=2);i,j=linear_sum_assignment(costs);assert np.array_equal(i,j)
        cd=pd.DataFrame(conds);cd.to_csv(dest/'condition_model_scores.csv',index=False)
        cs=cd.groupby(['scope','seed','condition'])[cols].mean().reset_index();cs.to_csv(dest/'condition_seed_scores.csv',index=False)
        cs.groupby(['scope','condition']).agg(rmse_mean=('engine_rmse','mean'),rmse_std=('engine_rmse','std'),mae_mean=('engine_mae','mean')).reset_index().to_csv(dest/'condition_summary.csv',index=False)
      e.save(dest/'verification.json',dict(passed=True,models=25,new_training_runs=0,test_used_for_selection=False,unchanged_checkpoints=True,dataset=a.dataset,test_files={p.name:digest(p) for p in paths},test_motors=n,short_history_motors=int((raw[:,0,None]==np.arange(1,n+1)).sum(axis=0).astype(int).__lt__(40).sum())))
      e.save(dest/'checkpoint_provenance.json',provenance)
      fig,ax=plt.subplots(figsize=(7,4));g=table[table.scope=='official_last'];ax.scatter(g.seed.astype(str),g.engine_rmse,alpha=.7);ax.set(xlabel='Training seed (five existing fold models each)',ylabel='Official-last RMSE (cycles)',title=a.architecture);fig.tight_layout();fig.savefig(dest/'test_scores.png',dpi=140);plt.close(fig)
      lines=[f'# {a.dataset.upper()} — {a.architecture}: resmî test','',
      'Mevcut 25 dış-fold refit checkpointi doğrudan kullanıldı. Ek eğitim, testte scaler fit veya test sonucuyla ayar seçimi yapılmadı.',
      'Her seed için beş modelin ayrı skorlarının aritmetik ortalaması, sonra beş seed ortalaması ve örnek standart sapması raporlanır. Bu ensemble tahmin skoru değildir; tek final model iddiası yoktur.',
      'official_last: motor başına son gözlemde tek tahmin. stride5: 40,45,50,... bitişleri; son gözlem bu ızgarada değilse yalnız official_last tablosuna girer. 40 çevrimden kısa test motorları official_last için ilk gözlem sola tekrarlanarak doldurulur, stride5 skoruna dahil edilmez.',
      'Ara pencere hedefi = resmî son RUL + gözlem uzunluğu − pencere bitişi; ardından cap125. Son gözlem hedefi resmî RUL dosyasından gelir. Tahminler ters standardize edilir, kırpılmaz. Bütün ölçütler çevrim biriminde motor dengelidir.',
      '| Kapsam | RMSE | MAE |','|---|---:|---:|']
      for s in summary.itertuples():lines.append(f'|{s.scope}|{s.rmse_mean:.3f} ± {s.rmse_std:.3f}|{s.mae_mean:.3f} ± {s.mae_std:.3f}|')
      (dest/'REPORT.md').write_text('\n'.join(('\n'+line if line.startswith('|') and (i==0 or not lines[i-1].startswith('|')) else line) for i,line in enumerate(lines))+'\n');print(summary.to_string(index=False))
if __name__=='__main__':main()
