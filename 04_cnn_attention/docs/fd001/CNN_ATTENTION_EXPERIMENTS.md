# FD001 — üç CNN okuma yöntemi ve son zaman konumu deneyi

Bu dört modelin **tamamı FD001** üzerindedir. FD002 dosyaları veya eğitimleri bu çalışmaya dahil değildir. Önceki deneyler taşınmadı/silinmedi.

## Depo yerleşimi

| Çalışma | Kaynak | Sonuç |
|---|---|---|
| CNN+Flatten; CNN+Self-attention+Flatten; CNN+Self-attention+Attention pooling | `experiments/fd001/cnn_attention_comparison/` | `results/fd001/cnn_attention_comparison/` |
| CNN+Self-attention+son zaman konumu | `experiments/fd001/cnn_self_attention_last/` | `results/fd001/cnn_self_attention_last/` |

İlk çalışma kullanıcı tarafından ColabCPU'da çalıştırıldı; sonuç ZIP'i doğrulanarak alındı. Son çalışma aynı gönderilen kaynaklardan yerelCPU'da yürütüldü. İlk çalışma525, son çalışma175checkpoint içerir. Toplam700model ağırlığı, öğrenme geçmişleri, sensör/hedefscaler'ları, adayseçimleri, tahminler, grafikler ve doğrulamalar saklanır.

[Ortak karşılaştırma raporu](../../reports/fd001/cnn_attention_comparison.md) · [Son konum raporu](../../reports/fd001/cnn_self_attention_last.md) · [Çalıştırılmış sonuç notebook'u](../../notebooks/fd001/cnn_attention_results.ipynb).

## Korunan ortak yöntem

FD00114sensör; pencere40,cap125; eğitim/içdoğrulama/dışdeğerlendirme stride5. Aynı motor bazlı dış5/iç3 ve101,211,307,1001,2030tohumları. SensörStandardScaler yalnız ilgili eğitim motorlarının ham satırlarından; hedef cap125sonrası eğitim pencerelerinde motor dengeli ortalama ve popülasyonstd ile standardize edilir. Metrikler dönüşümden sonra gerçekçevrim biriminde. Motor dengeli MSE,RMSE,MAE; hiçbir motor eğitim ve validation'a karışmaz.

CNN16→16→16,kernel5→3→3,causalpadding,convstride1. Attention2head/16boyut,dropout0,residual veLayerNorm. BaşlıkDense16→ReLU→Dropout0,2→Linear1. AdamWlr0,003/0,0001,weightdecay0,001yalnız matrislere,bias/LayerNormaffine'da0;betas0,9/0,999,eps1e-8,batch256,clip1,max100,patience6,min_delta0,05çevrim. Scheduler/augmentasyon/ensemble yok.

Her mimari kendi LR'sini3innereniyiRMSE ortalamasıyla seçer;3bestepoch medyanıyla80motorda sıfırdanrefit. Sonrefitte ayrı validation/earlystop yok. Bütün içseçimler dışdeğerlendirmeden önce tamamlanır. İlkdeney450inner+75refit, son deney150inner+25refit. Resmîtest kullanılmaz.

Son deneyde yalnız Flatten640 yerine self-attentionsonrası sonkonum16 ve buna bağlı Densegirdisi640→16 değişmiştir. Parametre14.097→4.113. Eğitim/selection/run fonksiyonlarının AST'leri referansla aynı. Katmanboyutu değiştiği için aynıseed ile sonraki rastgele başlangıç değerleri birebir aynı olmak zorunda değildir; kapasite de değişir.

## Kaynak ve çıktı bütünlüğü

`experiments/.../src/`,ilgili config ve doğrulama/rapor kodları eğitimde kullanılan haliyle korunur. `package_manifest.json` orijinalpaketin kimliğidir; Colabnotebook'u ve yükleme/Drive hücreleri depoya taşınmadığından tamColabpaketi yeniden oluşturulduğu iddia edilmez. `provenance/imported_results_sha256.json` aktarılan sonuçların dosya hash'lerini içerir.

Depo girişbetiği `scripts/fd001/attention_experiment.py`, hamveri yolunu ortak doğrulanmış `../01_veri_yukleme/data/raw/CMAPSSData/train_FD001.txt` dosyasına yönlendirir. Model/eğitimhesabı değişmez. Kaynak altındaki eski pipeline'ı doğrudan kullanmak yerine aşağıdaki komutları kullanın; böylece Colabklasörü veya dışworkspace yoluna bağımlılık olmaz.

Özgün sonuç JSON/CSV/PT/PNG dosyaları değiştirilmez. Yeni bağımsız doğrulama `repository_audit/` içine yazılır. FarklıCPU/ortamlarda float32yeniden üretim için tahmin toleransı0,001çevrim, metrik toleransı0,0001çevrim; dosya hash'leri, motorbölmeleri, aday/epochkararları ve scalerhesapları tam kontrol edilir. Kullanıcının ilk525checkpoint'inde önceki bağımsız kontrolde en büyük tahmin farkı0,00006782çevrimdi. Bu toleranslar eğitim/sonuç skorlarını değiştirmez.

## Çalıştırma

Depokökünde gerekli paketler `experiments/fd001/cnn_attention_comparison/requirements*.txt` içinde pinlenmiştir. Eğitim CPU'da2thread kullanır.

```bash
python scripts/fd001/attention_experiment.py check --experiment cnn_attention_comparison
python scripts/fd001/attention_experiment.py check --experiment cnn_self_attention_last
python scripts/fd001/attention_experiment.py verify --experiment cnn_attention_comparison
python scripts/fd001/attention_experiment.py verify --experiment cnn_self_attention_last
python -m pytest -q tests/fd001/test_attention_import.py
```

Yeni eğitim istenirse **ayrı çıktı klasörü** gerekir; arşiv sonuçlarına eğitim yazılması girişbetiğince engellenir:

```bash
python scripts/fd001/attention_experiment.py preflight --experiment cnn_self_attention_last --out data/runs/fd001_last
python scripts/fd001/attention_experiment.py run --experiment cnn_self_attention_last --out data/runs/fd001_last
```

Aynı yeni çıktı klasöründe epochcheckpoint'inden devam edilir. Tamamlanan koşular hashkontrolüyle atlanır. Bu GitHubaktarımı sırasında yeniden eğitim yapılmadı.
