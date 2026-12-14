"""Collect 12 verified tests; document exact archive/data/checkpoint provenance."""
import json,hashlib,platform
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from layout import format_markdown, REPO,ARCHS,DATASETS,experiment_name,training_dir,result_dir,report_dir
names=['CNN → Flatten','CNN → Self-attention → Flatten','CNN → Self-attention → Attention pooling','CNN → Self-attention → Son konum']
def main():
    rows=[];audit=[];lines=['# CNN attention — FD001, FD002 ve FD004 resmî test değerlendirmesi','',
    'Dört CNN mimarisi, eğitildikleri veri kümesinin resmî test dosyalarında değerlendirildi: 12 ayrı deney. Her deneyin 25 mevcut dış-fold refit modeli doğrudan kullanıldı; toplam 300 checkpoint çıkarımı. Yeniden eğitim veya test sonucuyla ayar seçimi yapılmadı.','',
    '## Değerlendirme kuralı','',
    'Daha önceki dört LSTM deneyinin test kuralı aynen korundu. Pencere 40, cap 125. Sensor/hedef scalerları ve FD002/FD004 K-Means kayıtları her modelin kendi eğitiminden yüklenir; testte fit yapılmaz. Motorların kronolojik sırası korunur.',
    '`official_last`: her motorun son gözleminde bir tahmin. 40 çevrimden kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. `stride5`: 40,45,50,... çevrimlerde biten bütün uygun pencereler; kısa motorları içermez. Ara hedef=resmî son RUL+son gözlem çevrimi−pencere bitiş çevrimi; sonra cap 125. Tahminler ters standardize edilir ve kırpılmaz.',
    'Önce her model için motor dengeli RMSE/MAE hesaplanır. Her seed içinde beş modelin skorları aritmetik ortalanır; tablolar beş seed ortalaması ± örnek standart sapmasıdır. Ensemble tahmin skoru veya tek bir final model skoru değildir. Fold modelleri bağımsız tekrarlar olarak yorumlanmaz.','',
    '## Veri ve model eşleştirmesi','',
    '| Küme | Eğitim motoru | Resmî test motoru | Sensör | Kısa test geçmişi |','|---|---:|---:|---:|---:|']
    for ds,train_count in zip(DATASETS,[100,260,249]):
        v=json.loads((result_dir(ds,ARCHS[0])/'verification.json').read_text());p=json.loads((training_dir(ds,ARCHS[0])/'protocol.json').read_text())
        lines.append(f'|{ds.upper()}|{train_count}|{v["test_motors"]}|{len(p["config"]["sensors"])}|{v["short_history_motors"]}|')
    lines+=['','FD001’de ilk üç model `cnn_attention_comparison`, son konum modeli `cnn_self_attention_last` arşivinden alındı. FD002 ve FD004 kendi `cnn_attention_4model` arşivlerinden alındı. Küme değiştirerek model veya scaler kullanılmadı.','']
    for ds in DATASETS:
        root=report_dir(ds);check=json.loads((root/'official_test_report_verification.json').read_text());assert check['passed'] and check['models']==100
        lines += [f'## {ds.upper()} sonuçları','', '| Model | Dış CV RMSE | Son gözlem test RMSE | Son gözlem test MAE | Stride5 test RMSE |','|---|---:|---:|---:|---:|']
        current=[]
        for arch,label in zip(ARCHS,names):
            d=result_dir(ds,arch);v=json.loads((d/'verification.json').read_text());assert v['passed'] and v['models']==25 and v['new_training_runs']==0
            assert v['dataset']==ds and v['architecture']==arch and v['training_experiment']==experiment_name(ds,arch)
            provenance=json.loads((d/'checkpoint_provenance.json').read_text());assert len(provenance)==25
            for q in provenance:
                p=training_dir(ds,arch)/q['checkpoint']
                for fn,key in [('weights.pt','sha256'),('scaler.json','scaler_sha256'),('target_scaler.json','target_scaler_sha256')]:assert hashlib.sha256((p/fn).read_bytes()).hexdigest()==q[key]
            summary=pd.read_csv(d/'summary.csv').set_index('scope');last=summary.loc['official_last'];stride=summary.loc['stride5']
            cv=next(s for s in json.loads((training_dir(ds,arch)/'summary.json').read_text()) if s['architecture']==arch)
            f=lambda mean,std:f'{mean:.3f} ± {std:.3f}'
            lines.append(f'|{label}|{f(cv["rmse_mean"],cv["rmse_std"])}|{f(last.rmse_mean,last.rmse_std)}|{f(last.mae_mean,last.mae_std)}|{f(stride.rmse_mean,stride.rmse_std)}|')
            for scope,s in summary.iterrows():rows.append(dict(dataset=ds,architecture=arch,scope=scope,**s.to_dict()))
            audit.append(v);current.append((label,float(last.rmse_mean)))
        best=min(current,key=lambda x:x[1]);lines+=['',f'Bu kümede son gözlem testinde en düşük ortalama RMSE: {best[0]} ({best[1]:.3f}). Bu yalnız gözlenen sonuç sıralamasıdır; istatistiksel anlamlılık veya her veri kümesinde üstünlük iddiası değildir. Test sonucuyla model ayarları değiştirilmedi.','']
        if ds!='fd001':
            cond=pd.read_csv(root/'official_test_condition_comparison.csv');last=cond[cond.scope=='official_last'];lines+=['| Model | Son gözlemde en yüksek hata koşulu | RMSE |','|---|---|---:|']
            for arch,label in zip(ARCHS,names):
                g=last[last.architecture==arch];z=g.loc[g.rmse_mean.idxmax()];lines.append(f'|{label}|C{int(z.condition)+1}|{z.rmse_mean:.3f}|')
            lines+=['','Koşul pencerenin son çevriminden gelir; diğer çevrimlerin aynı koşulda olduğu varsayılmaz. Her motor–koşul eşit motor ağırlığıyla değerlendirilir. Foldlardaki koşul merkezleri doğrulanmıştır. Koşullarda motor sayısı ve RUL dağılımı farklıdır; hata farkı doğrudan koşulun nedensel etkisi değildir.',f'![{ds.upper()} koşul hataları](../{root.relative_to(REPO)}/official_test_condition_errors.png)','']
        lines += [f'[Ayrıntılı {ds.upper()} test raporu](../{root.relative_to(REPO)}/OFFICIAL_TEST_REPORT.md)','']
    lines+=['## Doğrulama ve yeniden üretim','',
    'Orijinal eğitim arşivlerinin kaynak kodu/veri/sonuç hashleri kontrol edildi. Seed, fold, aday mimari ve eğitim motorları checkpoint kayıtlarıyla eşleştirildi. Bütün test çıkarımlarında ağırlık hashleri değişmedi. Genel ve koşul bazlı metrikler kaydedilmiş tahmin CSV dosyalarından yeniden hesaplandı (float32 CSV yuvarlaması için 1e-5 çevrim tolerans). Seed ortalamaları tekrar doğrulandı. Pencereleme fonksiyonu LSTM test fonksiyonuyla AST düzeyinde aynıdır; kısa geçmiş/hedefleme ve veri-kümesi eşleştirme testleri geçti.',
    'Dış CV ve son gözlem test tabloları farklı örnek grupları kullanır; aralarındaki fark doğrudan overfitting ölçüsü değildir. Test verisinde eğitim eğrisi veya train–validation gap hesaplanmadı. Eğitim sonuçları korunmuştur. SHAP/LIME uygulanmadı.',
    '[Çalıştırma komutları ve dosya eşleştirmesi](../scripts/cnn_attention/README.md)']
    out=REPO/'reports/cnn_attention_official_tests';out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    (out/'verification.json').write_text(json.dumps(dict(passed=True,experiments=12,checkpoints=300,new_training_runs=0,environment={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},experiments_detail=audit),indent=2)+'\n')
    # Main report sits at reports/ so all relative links above resolve.
    (REPO/'reports/cnn_attention_official_tests.md').write_text(format_markdown(lines))
    print(pd.DataFrame(rows).query("scope=='official_last'").to_string(index=False))
if __name__=='__main__':main()
