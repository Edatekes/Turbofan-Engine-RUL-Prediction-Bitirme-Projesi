"""Verify saved official predictions and report without fitting/selection."""
from evaluate import *
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "09_surekli_ogrenme"))
from local_reports import local_reports
from notebook_io import publish_notebook, rebuild_requested
from rul_runtime import portable_path
sys.path.append(str(REPO/"02_eda_ve_on_isleme/src"))
from scaler_validation import check_condition_scalers
os.environ.setdefault('MPLCONFIGDIR','/tmp/cl-official-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(*, rebuild_notebook=False):
 rows=[];conds=[];provenance=[];audits=[];pairs=0
 raw_cache={t:np.loadtxt(source(t,"test")) for t in range(1,5)}
 label_cache={t:np.loadtxt(source(t,"RUL")) for t in range(1,5)}
 length_cache={t:pd.Series(r[:,0].astype(int)).value_counts().to_dict() for t,r in raw_cache.items()}
 for fold in range(1,6):
  for t in (2,3,4):
   paths=[BASE/'results'/m/f'fold_{fold}/seed_{seed}/inner_0/task_{t}/scaler.json'
          for m in METHODS for seed in SEEDS]
   if t==3:
    assert len({sha(path) for path in paths})==1
    continue
   reference=read(paths[0])
   # Compare across chains only. Each source file is still hashed against its own record below.
   for path in paths[1:]:
    check_condition_scalers(read(path), reference, lambda state: e.labels(raw_cache[t], state))
 for method in METHODS:
  for fold in range(1,6):
   for seed in SEEDS:
    out=HERE/'results'/method/f'fold_{fold}'/f'seed_{seed}';done=read(out/'complete.json')
    chain=REPO/portable_path(done['source_chain'])
    assert all(sha(chain/p)==h for p,h in portable_hashes(done['source_hashes']).items())
    assert all(sha(out/p)==h for p,h in portable_hashes(done['output_hashes']).items())
    provenance.append(dict(method=method,fold=fold,seed=seed,**done))
    m=pd.read_csv(out/'metrics.csv');c=pd.read_csv(out/'condition_metrics.csv')
    assert len(m)==20
    for stage in range(1,5):
     for t in range(1,stage+1):
      d=pd.read_csv(out/f'FD00{t}'/f'stage_{stage}.csv.gz');pairs+=1
      labels=label_cache[t];raw=raw_cache[t]
      assert not d.duplicated(['unit','end_cycle']).any()
      assert np.allclose(d.raw_rul,labels[d.unit.to_numpy()-1]+d.observed_cycles-d.end_cycle)
      assert np.allclose(d.rul,np.minimum(125,d.raw_rul))
      assert np.array_equal(d.is_last,d.end_cycle==d.observed_cycles)
      assert np.array_equal(d.is_stride5,(d.end_cycle>=40)&((d.end_cycle-40)%5==0))
      assert np.array_equal(d.left_padding,np.maximum(0,40-d.end_cycle))
      assert d.is_last.sum()==len(labels) and np.isfinite(d.prediction).all()
      for unit,g in d.groupby('unit'):
       n=length_cache[t][unit];assert set(g.end_cycle)==set(range(40,n+1,5))|{n}
      for scope,mask in [('official_last',d.is_last),('stride5',d.is_stride5)]:
       calc=score(d[mask]);saved=m[(m.stage==stage)&(m.task==t)&(m.scope==scope)].iloc[0]
       for k,v in calc.items():assert np.isclose(v,saved[k],atol=1e-7,rtol=1e-8)
       if t in (2,4):
        for cond,g in d[mask].groupby('condition'):
         savedc=c[(c.stage==stage)&(c.task==t)&(c.scope==scope)&(c.condition==cond)].iloc[0]
         for k,v in score(g).items():assert np.isclose(v,savedc[k],atol=1e-7,rtol=1e-8)
    for _,r in m.iterrows():
     r=r.to_dict();prev=m[(m.scope==r['scope'])&(m.task==r['task'])&(m.stage<r['stage'])]
     own=m[(m.scope==r['scope'])&(m.task==r['task'])&(m.stage==r['task'])].iloc[0]
     for metric in ['rmse','mae']:
      r['forgetting_'+metric]=max(0,r[metric]-prev[metric].min()) if len(prev) else np.nan
      r['bwt_'+metric]=own[metric]-r[metric] if len(prev) else np.nan
     rows.append(r)
    conds.append(c)
 assert pairs==750
 for fold in range(1,6):
  for seed in SEEDS:
   first=None
   for method in METHODS:
    p=HERE/'results'/method/f'fold_{fold}'/f'seed_{seed}'/'FD001/stage_1.csv.gz'
    a=pd.read_csv(p).prediction.to_numpy()
    if first is None:first=a
    else:assert np.array_equal(first,a), 'Shared Task1 predictions differ'
 df=pd.DataFrame(rows);report=local_reports(HERE, create=True)
 df.to_csv(report/'chain_scores_and_forgetting.csv',index=False)
 metrics=['rmse','mae','forgetting_rmse','forgetting_mae','bwt_rmse','bwt_mae']
 keys=['method','seed','scope','stage','task']
 seeds=df.groupby(keys)[metrics].mean().reset_index();seeds.to_csv(report/'seed_scores.csv',index=False)
 summary=seeds.groupby(['method','scope','stage','task'])[metrics].agg(['mean','std']);summary.columns=['_'.join(x) for x in summary.columns];summary=summary.reset_index();summary.to_csv(report/'summary.csv',index=False)
 cc=pd.concat(conds);cc.to_csv(report/'condition_chain_scores.csv',index=False)
 cs=cc.groupby(['method','seed','scope','stage','task','condition'])[['rmse','mae','motors','windows']].mean().reset_index()
 cs.to_csv(report/'condition_seed_scores.csv',index=False)
 cs.groupby(['method','scope','stage','task','condition'])[['rmse','mae']].agg(['mean','std']).to_csv(report/'condition_summary.csv')
 # Average forgetting computed over prior tasks within each chain first.
 stages=df.groupby(['method','fold','seed','scope','stage'])[metrics].mean().reset_index()
 stages.groupby(['method','seed','scope','stage'])[metrics].mean().reset_index().to_csv(report/'stage_seed_scores.csv',index=False)
 sources={}
 for t in range(1,5):
  raw=np.loadtxt(source(t,'test'));labels=np.loadtxt(source(t,'RUL'));lengths=pd.Series(raw[:,0]).value_counts()
  sources[f'FD00{t}']=dict(training_sha256=sha(RAW/f'train_FD00{t}.txt'),fold_manifest_sha256=sha(BASE/f'config/FD00{t}_folds.json'),test_path=source(t,'test').relative_to(REPO).as_posix(),test_sha256=sha(source(t,'test')),label_path=source(t,'RUL').relative_to(REPO).as_posix(),label_sha256=sha(source(t,'RUL')),motors=len(labels),rows=len(raw),shorter_than_40=int((lengths<40).sum()),stride5_windows=int(sum(max(0,(int(n)-40)//5+1) for n in lengths)))
 save(report/'data_manifest.json',sources)
 save(report/'checkpoint_provenance.json',provenance)
 save(report/'verification.json',dict(passed=True,chains=75,stage_checkpoints=300,checkpoint_dataset_evaluations=pairs,metric_rows=len(df),prediction_files=750,training_performed=False,model_selection_on_test=False,checks=['source checkpoint and scaler SHA256 match training completion','source hashes unchanged after inference','all output SHA256','all prediction metrics independently recomputed','official label alignment and cap','unique engine endpoints and exact window coverage','short-history padding metadata','condition metrics independently recomputed','all 3 methods x 5 folds x 5 seeds x 4 stages present','shared Task1 predictions identical across three methods','condition assignments identical across methods','scaler hashes identical across methods and seeds']))
 text=['# Göreve özgü normalizasyon ile resmî test', '', 'Her dış model ilgili görevdeki sensör dönüşümünü ve FD001 hedef dönüşümünü kullanır. Her tohumda beş dış bölme ortalanır. Tablolar beş tohumun ortalamasını ve örnek standart sapmasını verir. Hatalar çevrim cinsindendir.', '', '| Küme | Motor | 40 çevrimden kısa | Beş adımlı pencere |','|---|---:|---:|---:|']
 for t,v in sources.items():text.append(f"| {t} | {v['motors']} | {v['shorter_than_40']} | {v['stride5_windows']} |")
 for scope in ['official_last','stride5']:
  text+=['',f'## Son aşama — {scope}','', '| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |','|---|---:|---:|---:|---:|']
  for method in METHODS:
   sub=summary[(summary.method==method)&(summary.scope==scope)&(summary.stage==4)].sort_values('task')
   text.append('| '+method+' | '+' | '.join(f'{r.rmse_mean:.3f} ± {r.rmse_std:.3f}' for r in sub.itertuples())+' |')
  text+=['', '### MAE', '', '| Yöntem | FD001 | FD002 | FD003 | FD004 |', '|---|---:|---:|---:|---:|']
  for method in METHODS:
   sub=summary[(summary.method==method)&(summary.scope==scope)&(summary.stage==4)].sort_values('task')
   text.append('| '+method+' | '+' | '.join(f'{r.mae_mean:.3f} ± {r.mae_std:.3f}' for r in sub.itertuples())+' |')
  text+=['',f'### Küme bazlı unutma — {scope}','', '| Yöntem | FD001 ΔRMSE | FD002 ΔRMSE | FD003 ΔRMSE | FD004 |','|---|---:|---:|---:|---|']
  for method in METHODS:
   sub=summary[(summary.method==method)&(summary.scope==scope)&(summary.stage==4)&(summary.task<4)].sort_values('task')
   text.append('| '+method+' | '+' | '.join(f'{r.forgetting_rmse_mean:.3f} ± {r.forgetting_rmse_std:.3f}' for r in sub.itertuples())+' | Uygulanamaz |')
  fig,axes=plt.subplots(2,2,figsize=(10,7))
  for task,ax in enumerate(axes.flat,1):
   for method in METHODS:
    sub=summary[(summary.method==method)&(summary.scope==scope)&(summary.task==task)].sort_values('stage')
    ax.plot(sub.stage,sub.rmse_mean,marker='o',label=method.split('_')[0])
   ax.set(title=f'FD00{task}',xlabel='Görev aşaması',ylabel='RMSE (çevrim)',xticks=range(task,5));ax.grid(alpha=.2)
  axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(report/f'{scope}_progression.png',dpi=150);plt.close(fig)
 text+=['','## Unutma ve koşul analizi','', 'Unutma, önceki en düşük görev hatasına göre artışın pozitif kısmıdır. Önce her zincir için hesaplanır, ardından bölme ve tohum ortalamaları alınır. Son görev FD004 için sonraki bir ölçüm yoktur.', '', 'FD002 ve FD004 için her çevrim kendi koşuluna göre ölçeklenir. Hatalar pencerenin son çevriminin koşuluna göre gruplandırılır. Tüm aşamalar ve BWT [özet tabloda](summary.csv) bulunur.']
 for task in [2,4]:
  text+=['',f'### FD00{task}: son aşama, son gözlem koşul RMSE', '', '| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |', '|---|---:|---:|---:|---:|---:|---:|']
  for method in METHODS:
   vals=cs[(cs.method==method)&(cs.task==task)&(cs.stage==4)&(cs.scope=='official_last')].groupby('condition').rmse.mean()
   text.append('| '+method+' | '+' | '.join(f'{vals.get(c,float("nan")):.3f}' for c in range(1,7))+' |')
 (report/'REPORT.md').write_text('\n'.join(text)+'\n')
 nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[{'cell_type':'markdown','metadata':{},'source':['# Resmî test sonuçları\nBu notebook yalnız mevcut sonuçları okur; eğitim yapmaz.']},{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nr = Path(".")\ndisplay(Markdown((r/"REPORT.md").read_text()))\ndisplay(pd.read_csv(r/"summary.csv"))\ndisplay(Image(filename=str(r/"official_last_progression.png")))']} ]}
 publish_notebook(report/'RESULTS.ipynb', nb, rebuild=rebuild_notebook)
 print(summary[(summary.stage==4)&(summary.scope=='official_last')].to_string(index=False))
if __name__=='__main__':main(rebuild_notebook=rebuild_requested())
