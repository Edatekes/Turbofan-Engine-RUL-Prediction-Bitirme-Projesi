# Adım 3 — FD001 sensör seçimi ve veri hazırlama

Bu adım, keşifsel veri analizinden (EDA) sonra FD001 eğitim verisinden 14 sensörlü bir tablo oluşturur. Her satır, bir motorun tek bir çevrimindeki ölçümlerini ve o çevrimde kalan faydalı ömrünü (RUL) içerir.

## Sensör seçimi

FD001 eğitim verisinde 1, 5, 10, 16, 18 ve 19 numaralı sensörler sabit değer aldığı için çıkarıldı. Yalnızca iki farklı değer alan 6 numaralı sensör de deney kapsamı dışında bırakıldı. Bu çalışmada 14 ve 15 sensörlü modeller karşılaştırılmadığı için sensör 6’nın tahmin başarısına katkısı hakkında genel bir çıkarım yapılamaz. Üç çalışma ayarı sütunu model girdisine dahil edilmedi.

Model girdisindeki sensör sırası aşağıdaki gibidir.

```text
sensor_2, sensor_3, sensor_4, sensor_7, sensor_8, sensor_9, sensor_11,
sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21
```

## Hazırlanan tablo

`02_eda_ve_on_isleme/data/processed/fd001/train_FD001_prepared.csv.gz` dosyası **100 motora ait 20.631 satır ve 17 sütun** içerir.

| Rol | Sütunlar |
|---|---|
| Kayıt anahtarları | `unit_number`, `time_in_cycles` |
| Model girdileri | `FEATURES` listesindeki 14 sensörün özgün değerleri |
| Hedef | `RUL` (motorun son çevrimi − mevcut çevrim) |

Motor kimliği, çevrim numarası ve hedef, modelin girdi özellikleri arasında yer almaz. Bu aşamada RUL’a üst sınır uygulanmaz. Ham RUL değerleri 0–361 çevrim arasındadır.

Betik yalnızca `train_FD001.txt` dosyasını okur. EDA ile aynı fonksiyonu kullanarak her eğitim motorunun etiketlerini kendi tamamlanmış çalışma geçmişinden hesaplar. Bu işlem motorlar ayrılmadan yapılır ve veriden herhangi bir ölçekleme parametresi öğrenilmez. Resmî test verileri bu hesaplamaya girmez.

## Çalıştırma ve kontroller

[Kurulumu ve veri indirme adımını](../../README.md) tamamlayın. Etkin Python ortamında depo kökünden çalıştırın.

```bash
python 02_eda_ve_on_isleme/src/fd001_preprocessing.py
python -m pytest 02_eda_ve_on_isleme/tests/test_fd001_preprocessing.py -q
```

Gerekli paketler [requirements.txt](../../requirements.txt) dosyasında listelenir. Betik otomatik indirme yapmaz. Ham dosya eksikse, SHA-256 değeri uyuşmazsa veya veri yapısı geçersizse işlem durur.

- Kayıt anahtarları ve sensör değerleri ham veriyle birebir karşılaştırılır.
- Her motor için RUL’un her çevrimde bir azaldığı ve son çevrimde sıfıra ulaştığı doğrulanır.
- CSV dosyası `float_precision='round_trip'` ile yeniden okunur ve tablonun tam eşitliği sınanır. Tekrarlanabilirlik için gzip zaman damgası sabitlenir.

Hazırlanan tablo yerelde tutulur ve Git’e eklenmez. Betik her çalıştırıldığında üretilen tabloyu ve `02_eda_ve_on_isleme/reports/fd001_preprocessing.json` doğrulama raporunu yeniler. Ham veri değişmez.

## Kapsam

Bu betik yalnızca FD001’i hazırlar. Satır silme, yumuşatma, aykırı değer kırpma, ek özellik üretme veya model eğitimi yapmaz. Beş dış bölmenin oluşturulması, ölçekleme, RUL üst sınırı ve pencereleme ayrı adımlardır. Ayrıntılar [model girdileri belgesinde](../../03_model_girdisi/README.md) açıklanır.
