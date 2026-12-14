"""Summarize completed experiments; never select or train using test scores."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
NAMES={'01_sirali':'Sıralı CNN–LSTM','02_paralel':'Paralel CNN–LSTM','03_paralel_frm':'Paralel + FRM','04_paralel_cbam':'Paralel + CBAM'}
def main():
    records=[];sources=[]
    for name,title in NAMES.items():
        p=ROOT/'fd001'/name/'results'
        assert json.loads((p/'verification.json').read_text())['passed']
        tv=json.loads((p/'official_test/verification.json').read_text());assert tv['passed'] and tv['new_training_runs']==0 and tv['models_used']==25
        summary=json.loads((p/'summary.json').read_text())[0]
        selected=json.loads((p/'selected_models.json').read_text())
        scores=pd.read_csv(p/'official_test/test_seed_scores.csv')
        diag=pd.read_csv(p/'inner_diagnostics.csv');sd=diag[diag.selected]
        row=dict(model=name,title=title,outer_rmse=summary['rmse_mean'],outer_rmse_std=summary['rmse_std'],outer_mae=summary['mae_mean'],outer_mae_std=summary['mae_std'],
            inner_train=summary['training_rmse'],inner_validation=summary['validation_rmse'],gap=summary['gap'],best_to_last=summary['degradation'],
            inner_budget_hits=int((diag.last_epoch==100).sum()),selected_budget_hits=int((sd.last_epoch==100).sum()),selected_best_epoch_mean=float(sd.best_epoch.mean()))
        for scope in ['stride5','official_last']:
            g=scores[scores.scope==scope]
            row[scope+'_rmse']=float(g.engine_rmse.mean());row[scope+'_rmse_std']=float(g.engine_rmse.std())
            row[scope+'_mae']=float(g.engine_mae.mean());row[scope+'_mae_std']=float(g.engine_mae.std())
        records.append(row)
        pd.DataFrame(selected).groupby(['hidden','lr','weight_decay']).size().reset_index(name='selections').to_csv(p/'hyperparameter_selection_counts.csv',index=False)
        src=ROOT/'fd001'/name
        sources.append(dict(model=name,checkpoint_verification=json.loads((p/'verification.json').read_text()),test_verification=tv))
        # Supplement per-model official test plots. All 25 models shown; no test winner.
        sm=pd.read_csv(p/'official_test/test_model_scores.csv')
        fig,axs=plt.subplots(1,2,figsize=(11,4))
        for ax,scope in zip(axs,['stride5','official_last']):
            for seed,g in sm[sm.scope==scope].groupby('seed'):ax.plot(g.fold,g.engine_rmse,'o-',label=str(seed))
            ax.set(xlabel='Outer-fold model',ylabel='Test RMSE (cycles)',title=scope);ax.legend(fontsize=7)
        fig.suptitle(title+' — existing checkpoints, inference only');fig.tight_layout();fig.savefig(p/'official_test/test_model_rmse.png',dpi=140);plt.close(fig)
    df=pd.DataFrame(records);df.to_csv(ROOT/'fd001/comparison.csv',index=False)
    (ROOT/'fd001/verification_summary.json').write_text(json.dumps(sources,indent=2))
    lines=['# FD001 — Dört CNN–LSTM deneyi','',
      'Dört deney ayrı yürütüldü. Mimari dışında aynı motor ayrımları, aday alanı ve eğitim kuralları kullanıldı. Test skorlarıyla model/ayar seçimi yapılmadı.',
      '## Mimariler',
      '| Deney | Akış |','|---|---|',
      '| Sıralı | Conv16/k5 → ReLU → Conv32/k3 → LSTM → son hidden → Dropout0,3 → Linear1 |',
      '| Paralel | Aynı girdide CNN ve LSTM → bütün zaman çıktılarında kanal concat → adaptive average pooling → Flatten → Dropout0,3 → Linear1 |',
      '| Paralel + FRM | Aynı paralel kollar; concat sonrasında kanal ağırlıklandırma FRM, sonra aynı başlık |',
      '| Paralel + CBAM | CNN kolunun çıkışına kanal32→8→32 ve zaman attention; sonra concat ve aynı başlık |',
      'İkinci convolution sonrasında ReLU yok. CNN zaman boyutu40 korunur. CNNstride1; pencere stride5. LSTM tek katman ve tek yönlü, hidden16/32. BatchNorm veya ek Dense gizli katmanı yok.',
      '## Ortak protokol',
      'FD001;14 sensör; pencere40;cap125;train/validation/outer/teststride5. Sensör ve motor dengeli hedef StandardScaler yalnız ilgili eğitim motorlarına fit. Motor dengeli standardizeMSE; RMSE/MAE ters dönüşümden sonra.',
      'Adagrad LR0,0003/0,001 × wd0,0001/0,00001 × hidden16/32=8aday. Initial accumulator0,1;eps1e-7;lr_decay0;weight decay bütün parametrelere. Clipnorm1. Scheduler yok. Batch256,max100epoch,patience10,min_delta0,03. Beş tohum101,211,307,1001,2030.',
      'Her modelde600iç eğitim+25refit; motorbazlıouter5/inner3. Aday seçimi üç iç en iyi RMSE ortalaması; refit bütçesi seçilen üç en iyi epoch medyanı. Sonrefit ayrıvalidation/earlystop kullanmaz. Resmî testte aynı25model aynen yüklenir; yeni eğitim yok.',
      '## Dış CV ve resmî test sonuçları',
      '| Model | Outer RMSE | Outer MAE | Test stride5 RMSE | Test son pencere RMSE |',
      '|---|---:|---:|---:|---:|']
    for r in records:
      lines.append(f"| {r['title']} | {r['outer_rmse']:.3f} ± {r['outer_rmse_std']:.3f} | {r['outer_mae']:.3f} ± {r['outer_mae_std']:.3f} | {r['stride5_rmse']:.3f} ± {r['stride5_rmse_std']:.3f} | {r['official_last_rmse']:.3f} ± {r['official_last_rmse_std']:.3f} |")
    lines+=['','Outer RMSE: her seed için farklı dış motorların tahminlerini birleştirip motor dengeli hesap. Test: aynı seed içindeki5modelin ayrı test skorlarının ortalaması, ardından5seed özeti. Test ensemble tahmin skoru değildir. ± seed örnekstandart sapması; bağımsız veri tekrarı veya güven aralığı değil.',
       'Testsonpencere: her100motora bir tahmin. Teststride5:40,45,...;kısa geçmişlerde ilk satırı sola tekrarlama. TestaraRUL=sonRUL+songözlemçevrimi-pencerebitişi,cap125. 125üstü/negatif tahminler kırpılmaz.',
       '## Öğrenme tanıları',
       '| Model | İç train RMSE | İç validation RMSE | Gap | En iyi-son validation artışı | 100 epoch’a ulaşan iç eğitim |',
       '|---|---:|---:|---:|---:|---:|']
    for r in records:lines.append(f"| {r['title']} | {r['inner_train']:.3f} | {r['inner_validation']:.3f} | {r['gap']:.3f} | {r['best_to_last']:.3f} | {r['inner_budget_hits']}/600 |")
    lines+=['','Eğitim ve doğrulama aynı stride5 ile ölçülür. Küçük gap tek başına başarı değildir: yüksek train/validation hatası yetersiz öğrenmeyle de uyumlu olabilir. Bütçeye ulaşmak tek başına daha uzun eğitimin faydalı olacağını kanıtlamaz. Hiçbir ayar gözlenen sonuçlara göre değiştirilmedi.',
      '## Sonuçların yorumu',
      'Bu dört kayıtlı deney içinde sıralı CNN–LSTM hem dış CV hem son-pencere testinde en düşük ortalama RMSE verdi. Bu, test sonucuna göre yeni bir model seçilip tekrar eğitildiği anlamına gelmez; bütün modellerin skorları korunmuştur.',
      'FRM ve CBAM, aynı paralel kontrolün üzerine bu deneyde iyileştirme getirmedi. Bu sonuç modüllerin bütün uygulamaları için genellenemez.',
      'Seçilen iç modellerde eğitim–doğrulama farkı yaklaşık0,4–0,5çevrim olsa da iki hata da yüksek. Özellikle CBAM’in600iç eğitiminin tamamı100epoch sınırına ulaştı; seçilen modellerin eğrileri bütçe sonunda hâlâ azalıyor. Bulgular belirgin aşırı öğrenmeden çok, bu eğitim reçetesi/bütçesi altında yetersiz yakınsamayla uyumludur. Bunun tek nedeninin öğrenme oranı, Adagrad veya mimari olduğu bu deneyle belirlenemez.',
      'Önceki stride1 değerlendirmeleriyle burada kullanılan stride5 skorları doğrudan eşdeğer değildir. Resmî test skorlarının görülmesinden sonra yapılacak ayar değişiklikleri aynı testin bağımsız nihai değerlendirme olma niteliğini sınırlar.',
      '## Dosyalar','Her deneyin results/ klasöründe protokol,600iç/25soncheckpoint,scaler,epochgeçmişleri,seçimtabloları,seedskorları,grafikler ve RESULTS.ipynb bulunur. official_test/ altında modelbaşına tahminler/skorlar ve kullanılan checkpointlerin hashleri vardır.']
    (ROOT/'fd001/REPORT.md').write_text('\n\n'.join(lines).replace('|\n\n|', '|\n|')+'\n')
    cells=[dict(cell_type='markdown',metadata={},source=['# FD001 CNN–LSTM karşılaştırması\nEğitim başlatmaz.']),dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=["from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\np=Path.cwd()\ndisplay(pd.read_csv(p/'comparison.csv'))\nfor f in sorted(p.glob('*/results/official_test/test_model_rmse.png')):\n    display(Image(filename=str(f)))\n"])]
    (ROOT/'fd001/COMPARISON.ipynb').write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python3','language':'python'}},nbformat=4,nbformat_minor=4),indent=2))
    print(df.to_string(index=False))
if __name__=='__main__':main()
