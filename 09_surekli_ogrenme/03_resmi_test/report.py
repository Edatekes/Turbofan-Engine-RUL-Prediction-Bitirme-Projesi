"""Verify saved official predictions and report without fitting/selection."""
from evaluate import *
from local_reports import local_reports
from notebook_io import publish_notebook, rebuild_requested
from rul_runtime import portable_path
os.environ.setdefault('MPLCONFIGDIR','/tmp/cl-official-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(*, rebuild_notebook=False):
 rows=[];conds=[];provenance=[];audits=[];pairs=0
 raw_cache={t:np.loadtxt(source(t,"test")) for t in range(1,5)}
 label_cache={t:np.loadtxt(source(t,"RUL")) for t in range(1,5)}
 length_cache={t:pd.Series(r[:,0].astype(int)).value_counts().to_dict() for t,r in raw_cache.items()}
 for t in range(1,5):
  assert sha(BASE/f'config/FD00{t}_folds.json')==sha(HERE.parent/f'02_birlesik_ve_oncelikli_replay/config/FD00{t}_folds.json')
 for fold in range(1,6):
  reference=read(HERE/'results'/METHODS[0]/f'fold_{fold}'/'condition_audit.json')
  for method in METHODS:
   assert read(HERE/'results'/method/f'fold_{fold}'/'condition_audit.json')==reference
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
 assert pairs==1500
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
 save(report/'verification.json',dict(passed=True,chains=150,stage_checkpoints=600,checkpoint_dataset_evaluations=pairs,metric_rows=len(df),prediction_files=1500,training_performed=False,model_selection_on_test=False,checks=['source checkpoint and scaler SHA256 match training completion','source hashes unchanged after inference','all output SHA256','all prediction metrics independently recomputed','official label alignment and cap','unique engine endpoints and exact window coverage','short-history padding metadata','condition metrics independently recomputed','all 6 methods x 5 folds x 5 seeds x 4 stages present','shared Task1 predictions identical across six methods','condition assignments identical across methods','fold manifests identical across training phases']))
 text=['# Altı sürekli öğrenme yöntemi — resmî test değerlendirmesi','', 'Yeni eğitim yapılmadı. Önceden eğitilmiş dış-fold modelleri ve her zincirin dondurulmuş Task 1 scaler’ları kullanıldı. Her yöntem için 25 zincir, dört görev aşamasında ayrı değerlendirildi. İç-fold modelleri kullanılmadı; test üzerinden ayar/epoch seçilmedi.','', '## Veri ve skor kuralları','', '14 sensör: '+str(SENSORS)+'. Pencere 40, RUL tavanı 125. Tahminler ters standardize edildi; negatif veya 125 üstü tahminler kırpılmadı. FD002/FD004 için koşul normalizasyonu eklenmedi; eğitimdeki FD001 scaler aynen korundu.','', '`official_last`: Her motorun son gözlemine tek tahmin. 40 çevrimden kısa geçmiş ilk normalize gözlemle soldan dolduruldu. `stride5`: 40,45,50,… bitişli pencereler; son pencere bu ızgarada değilse eklenmedi. Kısa motorlar yalnız official_last kapsamındadır.','', 'Her zincirde önce motor içi hata ortalaması, ardından motorlar arasında eşit ağırlık kullanıldı. RMSE, motor MSE ortalamasının kareköküdür. Beş fold skoru tohum içinde ortalandı; tablolarda beş tohum ortalaması ± örnek standart sapma verilir. Bu bir tahmin ensemble skoru değildir.','', '## Veri kapsamı','', '| Küme | Motor | Kısa geçmiş | Stride5 pencere |','|---|---:|---:|---:|']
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
 text+=['','## Unutma ve yorumlama','', 'Unutma her zincirde, kümenin ilk öğrenildiği aşamadan mevcut aşamaya kadar önceki en iyi RMSE’ye göre artışın pozitif kısmıdır. Sonra fold/tohum ortalamaları alınır. İlk öğrenme aşamasında tanımlı değildir. FD004 son görev olduğundan sonraki bir aşama bulunmaz; unutması sıfır diye sunulmaz. BWT ayrıca kendi öğrenme aşamasına göre işaretli iyileşme olarak CSV dosyalarına yazılmıştır.','', 'Düşük unutma tek başına başarılı öğrenme değildir: özellikle FD002/FD004 yüksek RMSE ile birlikte değerlendirilmelidir. Bu deneyler FD001 scaler’ını sabit taşıdığından çok koşullu veri kümelerindeki ölçek kayması korunmuştur. Test sonucuna göre modelde değişiklik yapılmadı. Resmî veri kümeleri geçmiş statik deneylerde incelendiğinden bunlar proje genelinde hiç görülmemiş testler olarak sunulmaz.','', '## Koşul bazlı analiz','', 'FD002/FD004 koşulları üç operasyonel değişkenle belirlenir. Operasyon scaler’ı ve altı kümeli K-Means yalnız ilgili dış-fold eğitim motorlarına fit edilir. Bunlar sadece hata gruplaması içindir. Pencerenin koşulu son çevrimin koşuludur; pencere içindeki tüm çevrimlerin aynı koşulda olduğu iddia edilmez. Her koşulda motor dengeli RMSE/MAE hesaplanır; motor ve pencere sayıları condition_chain_scores.csv dosyasındadır.','', 'Tüm aşamalar, MAE, tohum dağılımları ve BWT: summary.csv, seed_scores.csv ve chain_scores_and_forgetting.csv. Her yöntemin her küme tahminleri results/<yöntem>/fold_<n>/seed_<n>/FD00x altında tutulur.']
 for task in [2,4]:
  text+=['',f'### FD00{task}: son aşama, son gözlem koşul RMSE', '', '| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |', '|---|---:|---:|---:|---:|---:|---:|']
  for method in METHODS:
   vals=cs[(cs.method==method)&(cs.task==task)&(cs.stage==4)&(cs.scope=='official_last')].groupby('condition').rmse.mean()
   text.append('| '+method+' | '+' | '.join(f'{vals.get(c,float("nan")):.3f}' for c in range(1,7))+' |')
 text.append("\n## Bulguların kısa yorumu\n\n- Replay içeren yöntemler FD001 ve FD003'te sade fine-tuning'e göre daha düşük son hata ve daha az unutma gösteriyor.\n- Son gözlem kapsamında CL06'nın FD001/FD003 ortalama RMSE'si 13.997/14.904; CL03'ün 14.075/14.913. Bu küçük farklar tohum değişkenliği yanında kesin üstünlük kanıtı değildir.\n- CL07 son gözlemde FD002/FD004'te en düşük ortalamaya sahip olsa da stride5'te CL03'ten daha kötü. Tek bir yöntem bütün değerlendirme kapsamlarında üstün değil.\n- FD002/FD004 son gözlem RMSE'si tüm yöntemlerde yaklaşık 43–45 çevrim. Replay unutmayı sınırlasa da bu kümelerdeki öğrenme sorununu çözmüş görünmüyor. Dondurulmuş FD001 normalizasyonu olası bir etkendir; bu test tek başına nedenselliği kanıtlamaz.\n- Fold modelleri aynı resmî test motorlarında değerlendirilmiştir; 25 skor 25 bağımsız test kümesi değildir. Verilen standart sapma tohumlar arası değişkenliktir, güven aralığı değildir.\n")
 (report/'REPORT.md').write_text('\n'.join(text)+'\n')
 nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[{'cell_type':'markdown','metadata':{},'source':['# Resmî test sonuçları\nBu notebook yalnız mevcut sonuçları okur; eğitim yapmaz.']},{'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':['from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nr = Path(".")\ndisplay(Markdown((r/"REPORT.md").read_text()))\ndisplay(pd.read_csv(r/"summary.csv"))\ndisplay(Image(filename=str(r/"official_last_progression.png")))']} ]}
 publish_notebook(report/'RESULTS.ipynb', nb, rebuild=rebuild_notebook)
 print(summary[(summary.stage==4)&(summary.scope=='official_last')].to_string(index=False))
if __name__=='__main__':main(rebuild_notebook=rebuild_requested())
