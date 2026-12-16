from pathlib import Path
import json,sys,hashlib
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
assert json.loads((R/'verification.json').read_text())['passed']
sys.path.insert(0, str(R.parent))
from local_reports import local_reports

old = local_reports(R.parent / '01_temel_yontemler')
out = local_reports(R)
if not json.loads((out / 'replay_verification.json').read_text())['passed']:
    raise ValueError('Replay verification failed')
frames=[pd.read_csv(p/'chain_metrics.csv') for p in [old,out]]
assert all(len(f)==75 for f in frames)
table=pd.concat(frames,ignore_index=True);assert not table.duplicated(['method','fold','seed']).any();table.to_csv(out/'six_method_chain_metrics.csv',index=False)
fields=['final_rmse','final_mae','incremental_rmse','forgetting','bwt','fwt','plasticity','stability']
seed=table.groupby(['method','seed'])[fields].mean().reset_index();seed.to_csv(out/'six_method_seed_scores.csv',index=False)
summary=seed.groupby('method')[fields].agg(['mean','std']);summary.to_csv(out/'six_method_summary.csv')
evals=pd.concat([pd.read_csv(p/'outer_evaluation.csv') for p in [old,out]],ignore_index=True)
ref=evals[(evals.stage==1)&(evals.task==1)].pivot(index=['fold','seed'],columns='method',values='rmse');assert np.allclose(ref.to_numpy(),ref.iloc[:,0].to_numpy()[:,None],rtol=0,atol=1e-10)
last=evals[evals.stage==4].groupby(['method','task']).rmse.mean().unstack();last.to_csv(out/'six_method_final_task_rmse.csv')
lines=['# Altı sürekli öğrenme yönteminin karşılaştırması','','Altı yöntem aynı motor bölmelerini, 14 sensörü ve FD001 başlangıç ağırlıkları ile ölçekleyicilerini kullanır. Bu rapor outer CV sonuçlarıdır; resmî test kullanılmamıştır.','','| Yöntem | Dört görevin final ortalama RMSE | Average Forgetting | BWT |','|---|---:|---:|---:|']
for name,s in summary.iterrows():lines.append('|'+name+'|'+'|'.join(f'{s[(k,"mean")]:.3f} ± {s[(k,"std")]:.3f}' for k in ['final_rmse','forgetting','bwt'])+'|')
lines+=['','Önce her seed içinde beş dış fold ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız sayılmamıştır.','','## Son aşamada her görev','','| Yöntem | FD001 | FD002 | FD003 | FD004 |','|---|---:|---:|---:|---:|']
for name,row in last.iterrows():lines.append('|'+name+'|'+'|'.join(f'{row[t]:.3f}' for t in [1,2,3,4])+'|')
lines+=['','## Karşılaştırmanın sınırları','','CL04 ile CL03 karşılaştırması aynı Uniform Replay yapısına Online EWC eklenmesini inceler. CL06/CL07 motoru eşit, pencereyi motor içinde öncelikli seçer. Bunların CL03 ile farkı hem örnekleme hem öncelik politikasını içerir; yalnız priority etkisi olarak sunulmaz. CL06 ve CL07 arasında ise residual veya sabit referansa göre hata artışı sinyali değişir.','','Bütün replay yöntemlerinin depoladığı ham motor/pencere kayıtları eşleşme denetiminden geçmiştir. Priority örneklerin buffer’a alınmasını veya silinmesini belirlemez. Importance correction yoktur (beta0); priority yöntemlerinde replay loss düz örnek MSE ortalamasıdır, motor dengesi sampler ile sağlanır. Güncel veri motor dengeli MSE kullanmaya devam eder.','','Sabit FD001 scalerları çok koşullu kümelerde büyük standartlaştırılmış değerler üretir; düşük forgetting yeni görevlerin yeterince öğrenildiğini tek başına göstermez. Görev bazlı hatalar ve öğrenme eğrileri birlikte yorumlanmalıdır. Sonuçlara bakılarak ölçekleme veya hiperparametre değiştirilmedi.','','CL04/06/07 için 900 yeni görev eğitimi tamamlandı. 100 Task1 checkpointi yeniden eğitilmeden kullanıldı. EWC/Fisher yalnız CL04’te, öncelik güncellemeleri yalnız CL06/CL07’de uygulanır. Resmî test dosyaları hiçbir aşamada açılmadı.']
(out/'SIX_METHOD_COMPARISON.md').write_text('\n'.join(lines)+'\n')
(out/'comparison_provenance.json').write_text(json.dumps(dict(first_phase_metrics_sha256=hashlib.sha256((old/'chain_metrics.csv').read_bytes()).hexdigest(),matched_task1_scores=True,official_test_used=False),indent=2))
print(summary.to_string())
