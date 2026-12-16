import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/cl-remaining-mpl')
import sys,json,ast
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));import engine as e
from local_reports import local_reports

def main():
 assert json.loads((R/'verification.json').read_text())['passed'];out=local_reports(R, create=True);conditions={};audit=[]
 for t in [2,4]:
  rr=e.raw(t)
  for fold in range(1,6):
   ids,_=e.ids(t,fold,0);fit=rr[np.isin(rr[:,0],ids),2:5];sc=StandardScaler().fit(fit);km=KMeans(n_clusters=6,n_init=20,random_state=42).fit(sc.transform(fit));centers=sc.inverse_transform(km.cluster_centers_);order=np.lexsort((centers[:,2],centers[:,1],centers[:,0]));mapping=np.empty(6,int);mapping[order]=np.arange(6);labels=mapping[km.predict(sc.transform(rr[:,2:5]))]
   conditions[t,fold]={(int(row[0]),int(row[1])):int(c) for row,c in zip(rr,labels)}
   audit.append(dict(task=t,fold=fold,training_engines=ids,centers_raw=centers[order].tolist(),purpose='post-training condition error analysis only; not model preprocessing'))
 e.save(out/'condition_cluster_audit.json',audit);rows=[];rul=[];inputstats=[];fisherstats=[];buffers=[]
 for method in e.CFG['methods']:
  for fold in range(1,6):
   for seed in e.CFG['seeds']:
    root=R/'results'/method/f'fold_{fold}'/f'seed_{seed}';pred=pd.read_csv(root/'inner_0/predictions.csv')
    for (stage,t),d in pred.groupby(['stage','task']):
     if stage<t:continue
     if t in [2,4]:
      d=d.copy();d['condition']=[conditions[t,fold][int(u),int(c)] for u,c in zip(d.unit,d.end)]
      for c,g in d.groupby('condition'):rows.append(dict(method=method,fold=fold,seed=seed,stage=int(stage),task=int(t),condition=int(c)+1,**e.scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit.to_numpy())))
     group=pd.cut(d.target,[-1,25,50,75,100,125],labels=['0–25','(25,50]','(50,75]','(75,100]','(100,125]'])
     for label,g in d.groupby(group,observed=True):rul.append(dict(method=method,fold=fold,seed=seed,stage=int(stage),task=int(t),rul_group=str(label),**e.scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit.to_numpy())))
    fig,axes=plt.subplots(3,3,figsize=(12,9))
    for inner in [1,2,3]:
     for task in [2,3,4]:
      p=root/f'inner_{inner}'/f'task_{task}';h=pd.read_csv(p/'history.csv');ax=axes[inner-1,task-2];v=np.array([ast.literal_eval(s) for s in h.validation_by_task]);ax.plot(h.epoch,h.train_rmse,label='Current train');ax.plot(h.epoch,v[:,-1],label='Current validation');ax.plot(h.epoch,h.validation_rmse,ls='--',label='Seen-task mean validation');ax.set_title(f'Inner {inner}, Task {task}');ax.set_xlabel('Epoch');ax.set_ylabel('RMSE cycles')
    axes[0,0].legend(fontsize=6);fig.suptitle(f'{method} fold={fold} seed={seed}');fig.tight_layout();fig.savefig(out/f'{method}_fold{fold}_seed{seed}_curves.png',dpi=110);plt.close(fig)
    for inner in [0,1,2,3]:
     for task in [1,2,3,4]:
      p=root/f'inner_{inner}'/f'task_{task}'
      for filename,dest in [('input_audit.json',inputstats),('fisher_statistics.json',fisherstats)]:
       if (p/filename).exists():dest.append(dict(method=method,fold=fold,seed=seed,inner=inner,stage=task,**json.loads((p/filename).read_text())))
      if method in e.REPLAY_METHODS:
       buf=e.load(p/'state.pt')['buffer']
       for t,u in sorted(set(zip(buf['task'],buf['u']))):buffers.append(dict(method=method,fold=fold,seed=seed,inner=inner,stage=task,task=int(t),unit=int(u),windows=int(((buf['task']==t)&(buf['u']==u)).sum())))
 for name,data in [('condition_scores',rows),('rul_range_scores',rul),('input_scaling_diagnostics',inputstats),('fisher_statistics',fisherstats),('buffer_distribution',buffers)]:pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
 cd=pd.DataFrame(rows);s=cd.groupby(['method','seed','stage','task','condition'])[['rmse','mae']].mean().reset_index();s.to_csv(out/'condition_seed_scores.csv',index=False)
 s.groupby(['method','stage','task','condition'])[['rmse','mae']].agg(['mean','std']).to_csv(out/'condition_summary.csv')
if __name__=='__main__':main()
