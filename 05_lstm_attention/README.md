# LSTM ve dikkat mekanizmaları

[Veri hazırlığından](../README.md) sonra bu klasörde çalışın. Örnek FD001 ve LSTM Flatten içindir.

```bash
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py preflight --out runs/fd001/lstm_flatten
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py run --out runs/fd001/lstm_flatten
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
