import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/cl-remaining-mpl')
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notebook_io import publish_notebook, rebuild_requested

import json
import numpy as np,pandas as pd,matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));import engine as e
from local_reports import local_reports

def main(*, rebuild_notebook=False):
 assert json.loads((R/'verification.json').read_text())['passed'];out=local_reports(R, create=True);rows=[];allmat=[];cost=[]
 for method in e.CFG['methods']:
  for fold in range(1,6):
   for seed in e.CFG['seeds']:
    root=R/'results'/method/f'fold_{fold}'/f'seed_{seed}'/'inner_0';d=pd.read_csv(root/'evaluation.csv');d['method']=method;d['fold']=fold;d['seed']=seed;allmat.append(d)
    mat={(int(s.stage),int(s.task)):s.rmse for s in d.itertuples()};ma={(int(s.stage),int(s.task)):s.mae for s in d.itertuples()}
    forgetting=[max(0,mat[4,j]-min(mat[k,j] for k in range(j,4))) for j in [1,2,3]]
    rows.append(dict(method=method,fold=fold,seed=seed,final_rmse=np.mean([mat[4,j] for j in range(1,5)]),final_mae=np.mean([ma[4,j] for j in range(1,5)]),incremental_rmse=np.mean([np.mean([mat[t,j] for j in range(1,t+1)]) for t in range(1,5)]),forgetting=np.mean(forgetting),incremental_mae=np.mean([np.mean([ma[t,j] for j in range(1,t+1)]) for t in range(1,5)]),forgetting_mae=np.mean([max(0,ma[4,j]-min(ma[k,j] for k in range(j,4))) for j in [1,2,3]]),bwt=np.mean([mat[j,j]-mat[4,j] for j in [1,2,3]]),fwt=np.mean([mat[0,j]-mat[j-1,j] for j in [2,3,4]]),plasticity=np.mean([mat[j,j] for j in [2,3,4]]),stability=np.mean([mat[4,j] for j in [1,2,3]])))
    for inner in [0,1,2,3]:
     chain=root.parent/f'inner_{inner}'
     for task in [2,3,4]:
      h=pd.read_csv(chain/f'task_{task}/history.csv');f=json.loads((chain/f'task_{task}/fit.json').read_text());cost.append(dict(method=method,fold=fold,seed=seed,inner=inner,task=task,epochs=len(h),steps=int(h.steps.iloc[-1]),current_exposure=int(h.current_exposure.sum()),replay_exposure=int(h.replay_exposure.sum()),current_training_and_train_metric_seconds=h.seconds.sum(),best_epoch=f['best_epoch']))
  dm=pd.concat([d for d in allmat if d.method.iloc[0]==method]);matrix=dm[dm.stage>0].groupby(['stage','task']).rmse.mean().unstack();matrix=matrix.reindex(index=range(1,5),columns=range(1,5));matrix.values[np.triu_indices(4,1)]=np.nan
  fig,ax=plt.subplots(figsize=(6,4));im=ax.imshow(matrix.values,cmap='viridis');fig.colorbar(im,ax=ax,label='Motor-balanced RMSE');ax.set(xticks=range(4),xticklabels=['FD001','FD002','FD003','FD004'],yticks=range(4),yticklabels=['After T1','After T2','After T3','After T4'],title=method)
  for i in range(4):
   for j in range(4):
    if np.isfinite(matrix.values[i,j]):ax.text(j,i,f'{matrix.values[i,j]:.2f}',ha='center',color='white')
  fig.tight_layout();fig.savefig(out/f'{method}_rmse_matrix.png',dpi=140);plt.close(fig)
  matrix.to_csv(out/f'{method}_rmse_matrix.csv')
 pd.concat(allmat).to_csv(out/'outer_evaluation.csv',index=False);table=pd.DataFrame(rows);table.to_csv(out/'chain_metrics.csv',index=False);pd.DataFrame(cost).to_csv(out/'costs.csv',index=False)
 fields=['final_rmse','final_mae','incremental_rmse','incremental_mae','forgetting','forgetting_mae','bwt','fwt','plasticity','stability'];seeds=table.groupby(['method','seed'])[fields].mean().reset_index();seeds.to_csv(out/'seed_scores.csv',index=False);summary=seeds.groupby('method')[fields].agg(['mean','std','median']);summary.to_csv(out/'summary.csv');table.groupby(['method','fold'])[fields].mean().to_csv(out/'fold_seed_means.csv');table.groupby('method')[fields].quantile([.25,.5,.75]).to_csv(out/'descriptive_fold_seed_quantiles.csv')
 lines=['# Kalan üç sürekli öğrenme deneyi','', 'FD001 → FD002 → FD003 → FD004. Aynı 14 sensör, sabit Task1 scalerları, CNN–Self-attention–Son konum. Task1 checkpointleri yeniden eğitim yapılmadan doğrulanarak kullanıldı.','', '| Yöntem | Final ortalama RMSE | Average forgetting | BWT | FWT |','|---|---:|---:|---:|---:|']
 for method in e.CFG['methods']:
  s=summary.loc[method];lines.append('|'+method+'|'+'|'.join(f'{s[(k,"mean")]:.3f} ± {s[(k,"std")]:.3f}' for k in ['final_rmse','forgetting','bwt','fwt'])+'|')
 lines+=['','Her seed için beş dış fold skoru ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız örnek sayılmamıştır. RMSE motor dengeli ve gerçek çevrim birimindedir. Görevler eşit ağırlıklıdır. FWT yalnız görev zinciri tamamlandıktan sonra başlangıç ve önceki görev checkpointlerinden hesaplanmıştır.','', '## Yorumlama sınırları','', 'Sabit FD001 scalerları çok koşullu görevlerde büyük standartlaştırılmış girdiler üretebilir. Bu, CL yönteminin etkisi ile dağılım değişiminin birlikte değerlendirildiği bir deneydir; koşul bazlı normalizasyon kullanılmamıştır. Eski validation görevleri iç eğitimde checkpoint seçimi için kullanılabildiğinden offline validation-assisted CL olarak raporlanır.','', 'Replay depolaması motor dengelidir. CL04 global uniform örnekleme ve motor ağırlıkları kullanır. CL06/CL07 önce motoru uniform, sonra motor içi pencereyi öncelikle seçer; ikinci motor ağırlığı veya importance correction uygulanmaz. Son kısa batchte replay sayısı current/3 oranına yuvarlanır; loss ağırlıkları 0.75/0.25 kalır. Replay epoch başına daha fazla optimizer adımı yapar. Fisher diagonal empirical, örnek bazlı Gaussian NLL gradyanlarının karelerinden hesaplanır; batch gradyanı karesi değildir.','', 'Resmî test eğitim, scaler, Fisher, buffer veya model seçimine dahil edilmemiştir. Ayrı resmî test raporu yalnız bütün eğitim/doğrulama tamamlandıktan sonra üretilir. Önceki statik araştırmada aynı veri kümelerinin sonuçları görüldüğünden mimari seçimi bağımsız değildir.']
 (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
 import nbformat
 cells = [
  nbformat.v4.new_markdown_cell('# Continual learning results\nNo training is executed here.'),
  nbformat.v4.new_code_cell("import pandas as pd\nfrom IPython.display import display, Image\ndisplay(pd.read_csv('seed_scores.csv'))\ndisplay(pd.read_csv('costs.csv'))\n"),
  nbformat.v4.new_code_cell("display(pd.read_csv('six_method_seed_scores.csv'))\ndisplay(pd.read_csv('six_method_final_task_rmse.csv'))\n"),
  nbformat.v4.new_code_cell("display(Image(filename='CL04_ewc_uniform_replay_rmse_matrix.png'))\n"),
  nbformat.v4.new_code_cell("display(Image(filename='CL06_residual_priority_replay_rmse_matrix.png'))\n"),
  nbformat.v4.new_code_cell("display(Image(filename='CL07_forgetting_priority_replay_rmse_matrix.png'))\n"),
 ]
 notebook = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name":"python3", "display_name":"Python 3", "language":"python"}})
 publish_notebook(out/'RESULTS.ipynb', notebook, rebuild=rebuild_notebook)
 print(summary.to_string())
if __name__=='__main__':main(rebuild_notebook=rebuild_requested())
