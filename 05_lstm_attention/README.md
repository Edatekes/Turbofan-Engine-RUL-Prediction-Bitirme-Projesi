# LSTM ve dikkat mekanizmaları

[Veri hazırlığından](../README.md) sonra komutları etkin Python ortamında `05_lstm_attention/` klasöründen çalıştırın. Örnek FD001 ve LSTM Flatten içindir. [Hazır sonuçları](../GENEL_SONUCLAR.md) okumak için eğitim gerekmez.

Dört deneyde, aynı 16 → 32 → 16 birimli LSTM katmanlarının ürettiği zaman dizisinin kalan faydalı ömür (RUL) tahminine nasıl dönüştürüldüğünü karşılaştırıyoruz.

**[Resmî test sonuçları](#son-gözlem) · [Dış doğrulama](#dış-doğrulama) · [Ayrıntılı raporlar](#deneyler-ve-hazır-sonuçlar) · [Eğitim komutları](#eğitim)**

## Mimariler

| LSTM başlığı | Tahmin için kullanılan bilgi | Özellik sayısı |
|---|---|---:|
| Flatten | 40 zaman adımının çıktıları tek vektörde birleştirilir. | 640 |
| Self-Attention + Flatten | Zaman adımları arasındaki ilişkiler hesaplandıktan sonra tüm çıktılar tek vektörde birleştirilir. | 640 |
| Self-Attention + Attention Pooling | Self-attention çıktıları, her zaman adımına öğrenilen bir ağırlık verilerek toplanır. | 16 |
| Self-Attention + Last | Self-attention çıktısının son zaman adımı kullanılır. | 16 |

## Sensörler ve ön işleme

| Küme | Sensör numaraları (girdi sırasıyla) | Standartlaştırma |
|---|---|---|
| FD001 | 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21 | Her sensör için tek ortalama ve standart sapma |
| FD002 ve FD004 | 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21 | Her sensör için altı çalışma koşulunda ayrı ortalama ve standart sapma |

Motorlar pencereleme öncesinde ayrılır. Her bölmede dönüşümler yalnızca eğitim motorlarından öğrenilir. [Model girdisi](../03_model_girdisi/README.md) 40 çevrimlik bir penceredir. Eğitimde pencere 5 çevrim ilerler. Hedef RUL en fazla 125 çevrimdir.

## Sonuçlar

Tablolarda her hücre **RMSE / MAE** değerlerini çevrim cinsinden gösterir. Her iki ölçütte de düşük değer daha iyidir. Motorlar eşit ağırlık taşır.

### Dış doğrulama

Eğitim kümesinde her motor kendi dış katlamasında doğrulama için ayrılır. Tabloda beş rastgelelik tohumu için hesaplanan skorların ortalaması yer alır.

| LSTM başlığı | FD001 | FD002 | FD004 |
|---|---:|---:|---:|
| Flatten | 13,211 / 10,271 | 15,096 / 11,633 | 14,756 / 10,704 |
| Self-Attention + Flatten | 13,515 / 10,689 | 15,187 / 11,743 | 17,677 / 13,051 |
| Self-Attention + Attention Pooling | 14,267 / 10,821 | 16,152 / 12,272 | 16,008 / 11,263 |
| Self-Attention + Last | 13,410 / 10,044 | 15,001 / 11,413 | 14,772 / 10,591 |

### Son gözlem

**Ana resmî test ölçütü** her motorun bilinen son çevrimindeki tahmin hatasıdır. FD001’de 100, FD002’de 259 ve FD004’te 248 motor değerlendirilir. Geçmişi 40 çevrimden kısa motorlarda ilk gözlem pencerenin başında tekrarlanır.

| LSTM başlığı | FD001 | FD002 | FD004 |
|---|---:|---:|---:|
| Flatten | 13,426 / 9,968 | 13,786 / 10,527 | 14,153 / 10,547 |
| Self-Attention + Flatten | 13,711 / 10,355 | 13,894 / 10,545 | 16,564 / 12,893 |
| Self-Attention + Attention Pooling | 13,798 / 10,070 | 14,914 / 11,095 | 14,727 / 10,800 |
| Self-Attention + Last | 12,910 / 9,453 | 13,428 / 9,999 | 14,086 / 10,350 |

Üç kümede de **Self-Attention + Last** en düşük son gözlem RMSE ve MAE değerlerini verdi.

Her iki resmî test tablosunda da her tohum için beş dış modelin skorları, ardından beş tohumun sonuçları ortalanır. Her hücre 25 modelin ayrı ayrı değerlendirildiği sonuçları özetler.

### Beş çevrim aralıklı resmî test (stride5)

Her motor için 40, 45, 50… çevrimlerinde biten tam pencereler kullanılır. Son çevrim bu sıraya denk gelmiyorsa ayrıca eklenmez. Bu koşulu FD001’de 96, FD002’de 247 ve FD004’te 232 motor karşılar.

| LSTM başlığı | FD001 | FD002 | FD004 |
|---|---:|---:|---:|
| Flatten | 14,060 / 11,028 | 15,865 / 12,717 | 14,210 / 10,205 |
| Self-Attention + Flatten | 14,567 / 11,562 | 16,162 / 13,012 | 16,120 / 12,312 |
| Self-Attention + Attention Pooling | 14,731 / 11,491 | 17,308 / 13,675 | 15,214 / 10,530 |
| Self-Attention + Last | 13,496 / 10,377 | 15,339 / 11,988 | 14,139 / 9,982 |

## Deneyler ve hazır sonuçlar

| Küme | Deney kodu | Dış doğrulama | Resmî test |
| --- | --- | --- | --- |
| FD001 | [Dört mimari](experiments/fd001/lstm_attention_163216/) | [Karşılaştırma](results/fd001/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd001/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |
| FD002 | [Dört mimari](experiments/fd002/lstm_attention_163216/) | [Karşılaştırma](results/fd002/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd002/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |
| FD004 | [Dört mimari](experiments/fd004/lstm_attention_163216/) | [Karşılaştırma](results/fd004/lstm_attention_163216/REPORT.md) | [Test raporu](results/fd004/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |

### Mimarilere göre resmî test raporları

| LSTM başlığı | FD001 | FD002 | FD004 |
|---|---|---|---|
| Flatten | [FD001](results/fd001/lstm_attention_163216/lstm_flatten/official_test/REPORT.md) | [FD002](results/fd002/lstm_attention_163216/lstm_flatten/official_test/REPORT.md) | [FD004](results/fd004/lstm_attention_163216/lstm_flatten/official_test/REPORT.md) |
| Self-Attention + Flatten | [FD001](results/fd001/lstm_attention_163216/lstm_self_attention_flatten/official_test/REPORT.md) | [FD002](results/fd002/lstm_attention_163216/lstm_self_attention_flatten/official_test/REPORT.md) | [FD004](results/fd004/lstm_attention_163216/lstm_self_attention_flatten/official_test/REPORT.md) |
| Self-Attention + Attention Pooling | [FD001](results/fd001/lstm_attention_163216/lstm_self_attention_pooling/official_test/REPORT.md) | [FD002](results/fd002/lstm_attention_163216/lstm_self_attention_pooling/official_test/REPORT.md) | [FD004](results/fd004/lstm_attention_163216/lstm_self_attention_pooling/official_test/REPORT.md) |
| Self-Attention + Last | [FD001](results/fd001/lstm_attention_163216/lstm_self_attention_last/official_test/REPORT.md) | [FD002](results/fd002/lstm_attention_163216/lstm_self_attention_last/official_test/REPORT.md) | [FD004](results/fd004/lstm_attention_163216/lstm_self_attention_last/official_test/REPORT.md) |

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
