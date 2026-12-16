# FD004 — Dört CNN mimarisinin karşılaştırılması

Bu deneyde CNN + Flatten, CNN + Self-Attention + Flatten, CNN + Self-Attention + Attention Pooling ve CNN + Self-Attention + son zaman konumu karşılaştırılır. Model seçimi iç doğrulama sonuçlarına dayanır. Dış değerlendirme skorlarıyla yeniden seçim yapılmaz.

[Çapraz doğrulama raporu](../../../reports/fd004/cnn_attention_4model.md) · [Resmî test sonuçları](../../../results/fd004/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md)

## Yerel eğitim

[Kurulum ve veri hazırlığını](../../../../README.md) tamamlayın. Tüm komutları depo kökünden çalıştırın. Giriş betiği kaynak kodunu, deney ayarlarını ve `01_veri_yukleme/data/raw/CMAPSSData/train_FD004.txt` dosyasını doğrular. `package_manifest.json` özgün deney paketini tanımlar. Ham veriler ve ayrıntılı eğitim kayıtları yerelde oluşturulur.

Önce `preflight` ile kısa eğitim ve kesinti sonrası devam kontrollerini çalıştırın. Ardından `run` tam eğitimi, doğrulamayı ve raporlamayı yürütür. Çıktılar `04_cnn_attention/runs/fd004_cnn4/` altında tutulur. Hazır sonuçların bulunduğu `results/` klasörünü çıktı dizini olarak kullanmayın.

```bash
python 04_cnn_attention/scripts/fd004/attention_experiment.py preflight --experiment cnn_attention_4model --out 04_cnn_attention/runs/fd004_cnn4
python 04_cnn_attention/scripts/fd004/attention_experiment.py run --experiment cnn_attention_4model --out 04_cnn_attention/runs/fd004_cnn4
```

### İsteğe bağlı paralel eğitim

İç eğitim gruplarını iki süreçte yürütmek için aynı `preflight` adımından sonra tam eğitimi aşağıdaki betikle başlatın. Betik doğrudan `04_cnn_attention/runs/fd004_cnn4/` dizinini kullanır. Bu yolu seçerseniz yukarıdaki `run` komutunu ayrıca çalıştırmayın.

```bash
python 04_cnn_attention/experiments/fd004/cnn_attention_4model/provenance/parallel_execution.py
```

## Tamamlanmış eğitimi doğrulama

Aşağıdaki komut yalnızca **tamamlanmış yerel eğitim** için kullanılır. Yeni eğitim başlatmaz. `--out` eğitimde kullanılan dizini göstermelidir.

```bash
python 04_cnn_attention/scripts/fd004/attention_experiment.py verify --experiment cnn_attention_4model --out 04_cnn_attention/runs/fd004_cnn4
```

`check` ve `--out` verilmeden çalıştırılan `verify`, `results/` altında tam eğitim arşivi arar. Depodaki özetler bu arşivin tüm dosyalarını içermez.

## Resmî test

[Resmî test ve karşılaştırma kılavuzunu](../../../scripts/cnn_attention/README.md) izleyin. Dört mimariyi ayrı ayrı test edin. Her biri için `--dataset fd004` ve `--training-dir 04_cnn_attention/runs/fd004_cnn4` kullanın. Test çıktıları için `04_cnn_attention/runs/test/fd004/` altında her mimariye ayrı bir klasör verin.
