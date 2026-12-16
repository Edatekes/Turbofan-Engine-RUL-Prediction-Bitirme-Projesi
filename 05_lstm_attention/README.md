# LSTM ve dikkat mekanizmaları

[Veri hazırlığından](../README.md) sonra komutları etkin Python ortamında `05_lstm_attention/` klasöründen çalıştırın. Örnek FD001 ve LSTM Flatten içindir. [Hazır sonuçları](../GENEL_SONUCLAR.md) okumak için eğitim gerekmez.

## Deneyler ve hazır sonuçlar

| Küme | Deney kodu | Dış doğrulama | Resmî test |
| --- | --- | --- | --- |
| FD001 | [Dört mimari](experiments/fd001/lstm_attention_163216/) | [Karşılaştırma](results/fd001/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd001/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |
| FD002 | [Dört mimari](experiments/fd002/lstm_attention_163216/) | [Karşılaştırma](results/fd002/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd002/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |
| FD004 | [Dört mimari](experiments/fd004/lstm_attention_163216/) | [Karşılaştırma](results/fd004/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd004/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |

## Eğitim

`preflight` kısa eğitim denemeleri yapar. `run` tam eğitimin ardından aynı çıktı dizininde doğrulama yapar ve rapor üretir. Eğitim tamamlandıysa bu bloğu atlayın.

```bash
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py preflight --out runs/fd001/lstm_flatten
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py run --out runs/fd001/lstm_flatten
```

## Tamamlanmış eğitimi yeniden doğrulama

`verify` kayıtlı modelleri ve ölçekleyicileri denetler, dış değerlendirme tahminlerini kontrol eder. Eğitim başlatmaz. `run` başarıyla tamamlandıysa bu adım isteğe bağlıdır.

```bash
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py verify --out runs/fd001/lstm_flatten
```

Hem `verify --out` hem de resmî testteki `--training-dir` için eğitimde kullandığınız dizini verin. Alt deney kılavuzlarındaki uzun yolu kullandıysanız örneğin `runs/fd001/lstm_attention_163216/lstm_flatten` dizinini iki komutta da kullanın. Aynı deneyi iki farklı dizine kaydetmeyin.

## Resmî test

Doğrulama başarılı olduktan sonra aşağıdaki komut 25 dış modelle tahmin üretir. Yeniden eğitim yapmaz. Testte `--out` ayrı bir sonuç klasörüdür.

```bash
python scripts/lstm_attention/official_test.py --dataset fd001 --architecture lstm_flatten --training-dir runs/fd001/lstm_flatten --out runs/test/fd001/lstm_flatten
```

Diğer deneylerde tüm yollarda ve argümanlarda küme ile mimari adını birlikte güncelleyin. Kümeler `fd001`, `fd002`, `fd004`. Her kümede `lstm_flatten`, `lstm_self_attention_flatten`, `lstm_self_attention_pooling` ve `lstm_self_attention_last` ayrı eğitilir. [Sonuçlar](../GENEL_SONUCLAR.md).

## Yerel sonuçları karşılaştırma

Bir kümenin dört mimarisi için resmî testleri tamamlayın. Her mimarinin test çıktısını
`runs/test/<küme>/<mimari>/` altında tutun. Tek küme için örnek komut aşağıdadır.
FD002 ve FD004 için küme adını değiştirin.

```bash
python scripts/lstm_attention/report_test.py --dataset fd001
```

Üç kümenin tüm eğitimleri ve testleri tamamlandığında genel karşılaştırmayı oluşturun.

```bash
python scripts/lstm_attention/report_project.py
```

Her çalıştırma `runs/local_reports/` altında model ailesi, kapsam, UTC tarihi,
saat ve benzersiz kimlik içeren yeni bir klasör oluşturur. Komut, rapor yolunu ekrana yazar.
Tek küme için `OFFICIAL_TEST_REPORT.md`, üç küme için `YEREL_KARSILASTIRMA.md`
dosyasını açın. CSV tabloları ve ayrıntılı grafikler aynı rapor klasöründedir.
Genel rapor eğitim kayıtlarıyla ağırlıkları ve ölçekleyicileri de doğrular.
Eksik girdilerde işlem durur. Yayımlanmış sonuçlar ve önceki raporlar korunur.
