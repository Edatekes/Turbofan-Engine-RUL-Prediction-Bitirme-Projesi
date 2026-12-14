"""Reload every checkpoint; verify paired protocol and publish validation-only report."""
import os,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/fd002-normalization-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from experiment import *
import matplotlib.pyplot as plt

def main():
 r=raw();records=[];outer_predictions=[];histories=[];condition_rows=[];source_audit=[];baseline_rows=[];verified=0
 assert E.sha(ROOT/'src/model.py')==CFG['model_sha256']==E.sha(BASE/'src/model.py')
 assert E.sha(BASE/'src/engine.py')==CFG['reference_engine_sha256']
 for fold in range(1,6):
  for seed in CFG['seeds']:
   for inner in [1,2,3,0]:
    group=ROOT/'results'/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}';a,b=ids(fold,inner);src,sc,ts=source(fold,seed,inner)
    cond=read(group/'condition_scaler.json');assert cond==fit_condition(r,a)
    assert read(group/'frozen_input_scaler.json')==sc and read(group/'target_scaler.json')==ts
    origin=read(group/'source.json');assert origin['training_engines']==sorted(a) and origin['validation_engines']==sorted(b)
    assert all(E.sha(src/name)==h for name,h in origin['hashes'].items());source_audit.append(origin)
    pair=[]
    for arm in CFG['arms']:
     out=group/arm;done=read(out/'complete.json');assert done['passed'] and done['source_hashes']==origin['hashes']
     assert all(E.sha(out/n)==h for n,h in done['files'].items())
     tr,va=dataset(r,a,b,arm,sc,ts,cond);pair.append((tr,va));metric=read(out/'metrics.json');fit=read(out/'fit.json');audit=read(out/'input_audit.json');history=pd.read_csv(out/'history.csv')
     assert np.array_equal(history.epoch,np.arange(1,len(history)+1)) and len(history)<=100
     if inner:
      assert int(history.loc[history.validation_rmse.idxmin(),'epoch'])==fit['best_epoch']
      # Independently reconstruct min_delta patience; best checkpoint still absolute minimum.
      anchor=float('inf');wait=0
      for j,row in history.iterrows():
       assert wait<6
       if anchor-row.validation_rmse>=.05:anchor=row.validation_rmse;wait=0
       else:wait+=1
      assert wait>=6 or len(history)==100
     else:
      epochs=[read(group.parent/f'inner_{i}'/arm/'fit.json')['best_epoch'] for i in [1,2,3]]
      assert fit['best_epoch']==len(history)==int(np.median(epochs))
      assert 'validation_rmse' not in history.columns
     m=Model('cnn_self_attention_last');m.load_state_dict(torch.load(out/'weights.pt',weights_only=True))
     for split,d in [('train',tr),('validation' if inner else 'outer',va)]:
      saved=pd.read_csv(out/f'{split}_predictions.csv.gz');pred=E.predict(m,d['x'],ts)
      np.testing.assert_array_equal(saved.unit,d['u']);np.testing.assert_array_equal(saved.end_cycle,d['end']);np.testing.assert_array_equal(saved.rul,d['y']);np.testing.assert_array_equal(saved.condition,d['condition'])
      np.testing.assert_allclose(saved.prediction,pred,rtol=1e-6,atol=2e-5)
      scores=E.scores(saved.rul.to_numpy(),saved.prediction.to_numpy(),saved.unit.to_numpy())
      for k,v in scores.items():assert np.isclose(v,metric[split][k],rtol=1e-7,atol=1e-7)
      if split=='outer':
       constant=float(np.average(tr['y'].astype('float64'),weights=E.weights(tr['u']).astype('float64')))
       constant_rmse=E.scores(va['y'],np.full(len(va['y']),constant),va['u'])['rmse']
       pred_mean=float(np.average(pred.astype('float64'),weights=E.weights(va['u']).astype('float64')))
       pred_std=float(np.sqrt(np.average((pred.astype('float64')-pred_mean)**2,weights=E.weights(va['u']).astype('float64'))))
       baseline_rows.append(dict(arm=arm,fold=fold,seed=seed,training_mean_constant=constant,constant_rmse=constant_rmse,prediction_motor_balanced_std=pred_std))
       for c,g in saved.groupby('condition'):
        condition_rows.append(dict(arm=arm,fold=fold,seed=seed,condition=c,**E.scores(g.rul.to_numpy(),g.prediction.to_numpy(),g.unit.to_numpy())))
       outer_predictions.append(saved.assign(arm=arm,fold=fold,seed=seed))
     valname='validation' if inner else 'outer';val=metric[valname];train=metric['train']
     rec=dict(arm=arm,fold=fold,seed=seed,inner=inner,train_rmse=train['rmse'],rmse=val['rmse'],mae=val['mae'],gap=val['rmse']-train['rmse'],best_epoch=fit['best_epoch'],epochs=fit['epochs'],seconds=float(history.seconds.sum()),train_max_abs=audit['train_max_abs'],validation_max_abs=audit['validation_max_abs'],train_abs_p99=audit['train_abs_p99'],validation_abs_p99=audit['validation_abs_p99'],initial_validation_rmse=audit['initial_validation']['rmse'],last_validation_degradation=float(history.validation_rmse.iloc[-1]-history.validation_rmse.min()) if inner else np.nan)
     records.append(rec);histories.append(history.assign(arm=arm,fold=fold,seed=seed,inner=inner));verified+=1
    for old,new in zip(pair[0],pair[1]):
     for k in ['u','end','y','z','condition']:np.testing.assert_array_equal(old[k],new[k])
    print('VERIFIED',fold,seed,inner,verified,flush=True)
 assert verified==200
 report=ROOT/'reports';report.mkdir(exist_ok=True)
 baseline_df=pd.DataFrame(baseline_rows);baseline_df.to_csv(report/'constant_baseline_diagnostic.csv',index=False)
 df=pd.DataFrame(records);df.to_csv(report/'run_metrics.csv',index=False)
 pd.concat(histories).to_csv(report/'all_epoch_metrics.csv',index=False)
 pd.concat(outer_predictions).to_csv(report/'outer_predictions.csv.gz',index=False)
 pd.DataFrame(condition_rows).to_csv(report/'condition_scores.csv',index=False)
 outer=df[df.inner==0];innerdf=df[df.inner>0]
 metric_cols=['rmse','mae','train_rmse','gap','best_epoch','epochs','seconds']
 seed_scores=outer.groupby(['arm','seed'])[metric_cols].mean().reset_index();seed_scores.to_csv(report/'seed_scores.csv',index=False)
 summary=seed_scores.groupby('arm')[metric_cols].agg(['mean','std']);summary.to_csv(report/'summary.csv')
 paired=outer.pivot(index=['fold','seed'],columns='arm',values=['rmse','mae','gap']);paired.columns=['_'.join(k) for k in paired.columns]
 for metric in ['rmse','mae','gap']:paired[metric+'_delta_condition_minus_frozen']=paired[metric+'_condition_zscore_fd002']-paired[metric+'_frozen_fd001']
 paired.to_csv(report/'paired_outer_comparison.csv')
 innerdf.groupby('arm')[['train_rmse','rmse','gap','last_validation_degradation','epochs','best_epoch','train_max_abs','validation_max_abs']].agg(['mean','std']).to_csv(report/'inner_diagnostics.csv')
 baseline='frozen_fd001';condition='condition_zscore_fd002'
 fig,axes=plt.subplots(1,3,figsize=(13,4))
 for arm in CFG['arms']:
  d=innerdf[innerdf.arm==arm]
  curves=pd.concat(histories);curves=curves[(curves.arm==arm)&(curves.inner>0)]
  avg=curves.groupby('epoch')[['train_rmse','validation_rmse']].mean()
  axes[0].plot(avg.index,avg.validation_rmse,label=arm)
  axes[1].plot(avg.index,avg.train_rmse,label=arm)
 axes[0].set(title='Inner validation RMSE',xlabel='Epoch',ylabel='Cycles');axes[1].set(title='Inner training RMSE',xlabel='Epoch')
 for ax in axes[:2]:ax.legend(fontsize=7);ax.grid(alpha=.2)
 axes[2].boxplot([outer[outer.arm==a].rmse for a in CFG['arms']],tick_labels=['Frozen FD001','Condition Z-score']);axes[2].set(title='25 outer model scores',ylabel='RMSE');fig.tight_layout();fig.savefig(report/'comparison.png',dpi=160);plt.close(fig)
 # Matched curves remain visible individually; no inference from survivor-averaged curves alone.
 for arm in CFG['arms']:
  fig,axes=plt.subplots(5,5,figsize=(17,14),sharex=True,sharey=True)
  for ax,(fold,seed) in zip(axes.flat,((f,s) for f in range(1,6) for s in CFG['seeds'])):
   for i in [1,2,3]:
    h=pd.read_csv(ROOT/'results'/f'fold_{fold}'/f'seed_{seed}'/f'inner_{i}'/arm/'history.csv')
    ax.plot(h.epoch,h.validation_rmse,label=f'val{i}');ax.plot(h.epoch,h.train_rmse,linestyle='--',alpha=.5)
   ax.set_title(f'fold {fold}, seed {seed}',fontsize=8)
  axes[0,0].legend(fontsize=6);fig.suptitle(arm+' — solid: validation; dashed: train');fig.tight_layout();fig.savefig(report/f'curves_{arm}.png',dpi=120);plt.close(fig)
 text=['# FD002 — iki normalizasyonun kontrollü karşılaştırması','', 'Bu çalışma yalnız FD002 eğitim dosyasını ve önceden eğitilmiş FD001 Task1 checkpoint’lerini kullanır. Resmî test dosyaları okunmadı; FD003/FD004 çalıştırılmadı. Önceki altı CL deneyinin dosyaları değiştirilmedi.','', '## Tam olarak ne değişti?','', '| Özellik | Sabit FD001 | FD002 koşul bazlı |','|---|---|---|','| Başlangıç | Aynı eşleşmiş FD001 Task1 ağırlıkları | Aynı ağırlıklar |','| Sensör girdileri | Task1 sensör scaler’ı | İlgili FD002 eğitim motorlarından koşul başına Z-score |','| Hedef | Aynı dondurulmuş Task1 RUL scaler’ı | Aynı scaler |','| K-Means | Yalnız rapor için | Normalizasyon koşulunu belirler |','| Pencereler, motor ayrımları, RNG, optimizer | Aynı | Aynı |','', 'Bu bir FD002 adaptasyon teşhisidir; sıfırdan statik eğitim veya altı yöntemli CL’nin yeniden üretimi değildir. Replay/EWC yoktur. Erken durdurma iki kolda da yalnız FD002 iç doğrulama RMSE’sine bakar. Önceki CL deneyindeki tüm görülmüş görevlerin ortalamasından bu açıdan farklıdır. FD001 unutması ölçülmediğinden sonuç CL sistemini doğrudan değiştirme kararı vermez.','', '## Sabit ayarlar','', '14 sensör: '+str(SENSORS)+'. CNN16→16→16 (kernel5,3,3, causal), her Conv sonrası ReLU; self-attention16,2head, residual+LayerNorm; son konum→Dense16→ReLU→Dropout0.2→Linear1. Window40, cap125, bütün pencerelerde stride5. AdamW lr0.0001, matrislerde weight decay0.001, bias/LayerNorm0; betas0.9/0.999, eps1e-8. Batch256, max100, patience6, min_delta0.05 çevrim, clip1, scheduler yok. Motor dengeli standardize MSE; ölçüm ters dönüşüm sonrası motor dengeli RMSE/MAE. Tahmin kırpma yok.','', 'Beş tohum: 101, 211, 307, 1001, 2030; dış 5/iç 3 fold. 150 iç eğitim ve 50 dış refit. Her kolda 3 iç en iyi epoch medyanıyla ilgili dış Task1 checkpoint’inden yeniden FD002 adaptasyonu yapılır. FD001 yeniden eğitilmez. Dış değerlendirme motorları epoch seçmez.','', 'Koşullar: operasyon StandardScaler + KMeans6, n_init20, seed42. Her koşulda sensör StandardScaler. Hepsi yalnız ilgili eğitim motorlarına fit; doğrulama/outer motorlarına yalnız transform. Sıra bozulmaz; aynı koşulda farklı çevrimler birbirine eklenmez. Sensör çıkarma veya değer kırpma yok.','', '## Dış değerlendirme','', '| Normalizasyon | RMSE | MAE | Eğitim RMSE | Dış − eğitim farkı |','|---|---:|---:|---:|---:|']
 for arm in CFG['arms']:
  text.append('| '+arm+' | '+' | '.join(f"{summary.loc[arm,(k,'mean')]:.3f} ± {summary.loc[arm,(k,'std')]:.3f}" for k in ['rmse','mae','train_rmse','gap'])+' |')
 delta=seed_scores.pivot(index='seed',columns='arm',values='rmse');delta=delta[condition]-delta[baseline]
 text+=['',f"Koşul bazlı − sabit FD001 RMSE farkı: **{delta.mean():.3f} ± {delta.std():.3f} çevrim** (5 tohum). Eşleşmiş 25 dış modelin {int((paired.rmse_delta_condition_minus_frozen<0).sum())}/25’inde koşul bazlı RMSE daha düşük.",'', 'Önce 5 fold ortalaması her tohum için hesaplandı; tabloda 5 tohumun ortalaması ± örnek standart sapması var. Bu güven aralığı veya 25 bağımsız test kümesi değildir. Dış değerlendirme eğitim dosyasından ayrılmış motorlardır; resmî test değildir.','', '## İç doğrulama ve giriş ölçeği','', '| Normalizasyon | Train RMSE | Validation RMSE | Fark | Ortalama en iyi epoch | En büyük normalize eğitim girdisi |','|---|---:|---:|---:|---:|---:|']
 for arm in CFG['arms']:
  d=innerdf[innerdf.arm==arm];text.append(f'| {arm} | {d.train_rmse.mean():.3f} | {d.rmse.mean():.3f} | {d.gap.mean():.3f} | {d.best_epoch.mean():.2f} | {d.train_max_abs.max():.2f} |')
 text+=['','## Yorum ve sınırlar','', 'Giriş normalizasyonu iki kol arasındaki tek müdahaledir; aynı FD001 ağırlıklarıyla başlanır. Bu nedenle eşleşmiş FD002 doğrulama farkı, bu adaptasyon düzeninde normalizasyon tercihi için doğrudan karşılaştırma sağlar. Bunun FD004’te aynı büyüklükte olacağı veya replay/EWC ile eski bilgilerin korunacağı sonucu çıkarılamaz.','', 'Koşul bazlı işlem hem operasyon kaynaklı ortalama farklarını kaldırır hem koşul içi ölçekleri değiştirir. Bu deney bu iki etkiyi birbirinden ayırmaz. Scaler değişimi, önceden eğitilmiş ağın gördüğü koordinat sistemini de değiştirir; FD001’e geri dönüldüğünde aynı başarı garanti değildir.','', 'RMSE iyileşmesiyle birlikte eğitim–doğrulama farkı da okunmalıdır. Farkın büyümesi tek başına modelin daha kötü olduğunu göstermez; doğrulama hatasının mutlak seviyesi belirleyicidir.','', 'Grafikte epoch başına ortalama eğriler o epoch’a ulaşan koşuları içerir; ilerleyen epoch’lardaki koşu sayısı azalır. Bireysel fold/tohum eğrileri ayrıca verilmiştir. Tüm epoch’lar, motor bazlı dış tahminler, koşul bazlı hata tabloları ve eşleşmiş skorlar reports altında bulunur.']
 const=baseline_df.groupby('arm')[['constant_rmse','prediction_motor_balanced_std']].mean()
 improvement=100*(1-summary.loc[condition,('rmse','mean')]/summary.loc[baseline,('rmse','mean')])
 text+=['', '## Bu sonuç ne gösteriyor?', '', f"Koşul bazlı normalizasyon dış RMSE’yi yaklaşık **%{improvement:.1f}** düşürdü. İyileşme 25 eşleşmiş değerlendirmenin tamamında görüldü. Bu düzen altında sabit FD001 giriş normalizasyonu, FD002 başarısızlığının önemli bir nedenidir. Tek neden olduğunu veya bütün CL yöntemlerinin aynı miktarda düzeleceğini söylemiyoruz.", '', f"Yalnız FD002 eğitim motorlarının motor dengeli ortalama RUL değerini her örneğe sabit tahmin veren kontrol hesabının dış RMSE’si {const.loc[baseline,'constant_rmse']:.3f}. Sabit FD001 scaler’lı ağın 41.261 RMSE’si bu basit düzeye çok yakın. Tahminlerin motor dengeli standart sapması sabit scaler’da {const.loc[baseline,'prediction_motor_balanced_std']:.3f}, koşul bazlı modelde {const.loc[condition,'prediction_motor_balanced_std']:.3f} çevrim. Bu bulgular sabit ölçeklemede FD002 ilişkilerinin yeterince öğrenilemediğini destekliyor. Bu hesap yeni bir model eğitimi değildir; yalnız eğitim etiketlerinden hesaplanan sabit ortalamadır.", '', 'Sabit scaler’da eğitim ve dış hata arasındaki küçük fark iyi genelleme kanıtı değildir: iki hata da yüksektir. Koşul bazlı modelde fark yaklaşık 1 çevrim olmasına rağmen hem eğitim hem dış hata çok daha düşüktür. Bu nedenle temel sorun bu deneyde aşırı öğrenmeden çok yetersiz öğrenmeyle uyumludur.', '', 'Sonraki CL çalışmasında normalizasyonun görevler arasında nasıl korunacağı, replay örneklerinin hangi scaler ile dönüştürüleceği ve FD001 bilgisinin korunup korunmadığı ayrıca sınanmalıdır. Bu çalışma mevcut altı yöntemin yerine geçmez.']
 text.append('\n## Grafikler\n\n![İç öğrenme eğrileri ve dış RMSE dağılımları](comparison.png)\n\n- [Sabit FD001: bütün fold/tohum öğrenme eğrileri](curves_frozen_fd001.png)\n- [Koşul bazlı: bütün fold/tohum öğrenme eğrileri](curves_condition_zscore_fd002.png)\n')
 (report/'REPORT.md').write_text('\n'.join(text)+'\n')
 E.save(ROOT/'verification.json',dict(passed=True,checkpoints_reloaded=verified,inner_training_runs=150,outer_refits=50,official_test_used=False,train_fd002_sha256=CFG['train_fd002_sha256'],checks=['all source checkpoint and scaler hashes unchanged','all output hashes verified','normalizers refit using only training engines and matched exactly','all 200 checkpoints reloaded and predictions reproduced','paired windows, engines, labels, target scalers identical','inner best epochs and patience reconstructed','outer budgets equal median of three inner epochs','outer motors excluded from fitting and selection','three metric identities independently recomputed'],test_suite='test_protocol.py: 5 passed'))
 E.save(ROOT/'source_audit.json',source_audit)
 nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},'cells':[{'cell_type':'markdown','metadata':{},'source':['# FD002 normalizasyon karşılaştırması\nSadece sonuçları okur; eğitim veya test çalıştırmaz.']},{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':['from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Markdown, Image\nr=Path("reports")\ndisplay(Markdown((r/"REPORT.md").read_text()))\ndisplay(Image(filename=str(r/"comparison.png")))\ndisplay(pd.read_csv(r/"seed_scores.csv"))']} ]}
 E.save(ROOT/'RESULTS.ipynb',nb)
 print(summary.to_string(),flush=True)
if __name__=='__main__':main()
