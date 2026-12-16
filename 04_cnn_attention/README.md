# CNN ve dikkat mekanizmaları

Her veri kümesinde dört mimari karşılaştırılır. Temel CNN çıktısı düzleştirilir. Self-attention kullanan üç modelde ise düzleştirme, havuzlama veya son zaman adımı kullanılır.

## Deneyler ve hazır sonuçlar

| Küme | Deney kodu | Dış doğrulama | Resmî test |
| --- | --- | --- | --- |
| FD001 | [Çalıştırma betiği](scripts/fd001/attention_experiment.py) · [Deneyler](experiments/fd001/) | [Dört mimari](reports/fd001/cnn_attention_comparison.md) | [Test raporu](results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md) |
| FD002 | [Çalıştırma betiği](scripts/fd002/attention_experiment.py) · [Deneyler](experiments/fd002/) | [Dört mimari](reports/fd002/cnn_attention_4model.md) | [Test raporu](results/fd002/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) |
| FD004 | [Çalıştırma betiği](scripts/fd004/attention_experiment.py) · [Deneyler](experiments/fd004/) | [Dört mimari](reports/fd004/cnn_attention_4model.md) | [Test raporu](results/fd004/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) |

[Üç kümenin resmî test karşılaştırması](reports/cnn_attention_official_tests.md)

## Yerel çalıştırma

[Veriyi hazırlayın](../README.md#kurulum-ve-veriyi-hazırlama). [FD001 deney kılavuzu](docs/fd001/CNN_ATTENTION_EXPERIMENTS.md) dört mimariyi açıklar. Komutları etkin Python ortamında **depo kökünden** çalıştırın.

### Eğitim

Örnek, her iki sürekli öğrenme deneyinin de başlangıç modeli olan FD001 CNN Self-Attention Last içindir. Diğer deneylerin adları aşağıdaki tabloda yer alır. `preflight` kısa bir eğitim denemesi yapar. `run` tam eğitimi ve doğrulamayı gerçekleştirir. Eğitimi tamamladıysanız bu iki komutu atlayın.

```bash
python 04_cnn_attention/scripts/fd001/attention_experiment.py preflight --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
python 04_cnn_attention/scripts/fd001/attention_experiment.py run --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
```

### Eğitim sonrası doğrulama

Tamamlanmış bir eğitimi yeniden denetlemek için eğitimdeki deney adını ve çıktı dizinini kullanın. Bu adım eğitim başlatmaz.

```bash
python 04_cnn_attention/scripts/fd001/attention_experiment.py verify --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
```

### Sürekli öğrenme için başlangıç kontrolü

Yalnızca sürekli öğrenmeye geçecekseniz FD001 CNN Self-Attention Last eğitiminden sonra aşağıdaki komutu çalıştırın.

```bash
python 04_cnn_attention/task1.py
```

Her dış bölme ve tohum için iç doğrulamayla seçilen adayın üç iç modeli ve bir dış modeli kullanılır. Beş bölme ve beş tohum için toplam 75 iç ve 25 dış kayıt gerekir. [Denetleyici](task1.py) aday kimliğini, motor ayrımını, eğitim süresini, ağırlıkları ve iki ölçekleyiciyi kontrol eder. Veri dizinini veya dosyaları elle taşımayın. [Sürekli öğrenme adımlarına geçin](../CALISTIRMA.md#surekli).

## Bağımsız CNN testi

```bash
python 04_cnn_attention/scripts/cnn_attention/official_test.py --dataset fd001 --architecture cnn_self_attention_last --training-dir 04_cnn_attention/runs/fd001/cnn_self_attention_last --out 04_cnn_attention/runs/test/fd001/cnn_self_attention_last
```

Diğer CNN deneyleri için eğitim ve doğrulama komutlarında küme, deney adı ve çıktı klasörünü birlikte değiştirin. Her mimariyi ayrı test edin. Testte `--training-dir` eğitimdeki `--out` ile aynı olmalıdır. Test çıktıları için her mimariye ayrı bir klasör verin.

| Betik alt dizini ve küme | Deney | Test mimarileri |
|---|---|---|
| fd001 | cnn_self_attention_last | cnn_self_attention_last |
| fd001 | cnn_attention_comparison | cnn_flatten, cnn_self_attention_flatten, cnn_self_attention_pooling |
| fd002, fd004 | cnn_attention_4model | Yukarıdaki dört mimari |

Yerel eğitim için `run` doğrulamayı da yapar. Sonradan yalnızca yeniden denetlemek için aynı parametrelerle `verify` kullanın. `check` ve eğitim dizini verilmeden yapılan test eksiksiz eğitim arşivi bekler. Bu depoda özet sonuçlar bulunur.

## Yerel sonuçları karşılaştırma

Bir kümenin dört mimarisi için resmî testleri tamamlayın. Her mimarinin test çıktısını
`04_cnn_attention/runs/test/<küme>/<mimari>/` altında tutun. Tek küme için örnek komut aşağıdadır.
FD002 ve FD004 için küme adını değiştirin.

```bash
python 04_cnn_attention/scripts/cnn_attention/report_test.py --dataset fd001
```

Üç kümenin tüm eğitimleri ve testleri tamamlandığında genel karşılaştırmayı oluşturun.

```bash
python 04_cnn_attention/scripts/cnn_attention/report_project.py
```

Her çalıştırma `04_cnn_attention/runs/local_reports/` altında model ailesi, kapsam, UTC tarihi,
saat ve benzersiz kimlik içeren yeni bir klasör oluşturur. Komut, rapor yolunu ekrana yazar.
Tek küme için `OFFICIAL_TEST_REPORT.md`, üç küme için `YEREL_KARSILASTIRMA.md`
dosyasını açın. CSV tabloları ve ayrıntılı grafikler aynı rapor klasöründedir.
Genel rapor eğitim kayıtlarıyla ağırlıkları ve ölçekleyicileri de doğrular.
Eksik girdilerde işlem durur. Yayımlanmış sonuçlar ve önceki raporlar korunur.
