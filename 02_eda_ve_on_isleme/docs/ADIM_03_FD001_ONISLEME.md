# Adım 3 — FD001 sensör seçimi ve veri hazırlama

Bu aşama, EDA sonrasında kullanıcının onayladığı 14 sensörlü FD001 tablosunu
hazırlar. Ölçekleme, veri bölme, pencereleme veya model eğitimi yapmaz.

## Sabitlenen seçim

Model özellikleri, sırasıyla:

```text
sensor_2, sensor_3, sensor_4, sensor_7, sensor_8, sensor_9, sensor_11,
sensor_12, sensor_13, sensor_14, sensor_15, sensor_17, sensor_20, sensor_21
```

FD001'de sabit sensör 1, 5, 10, 16, 18, 19 çıkarıldı. İki değerli sensör 6 da
kullanıcının kararıyla çıkarıldı; ayrıca 14–15 sensör karşılaştırması yapılmayacak.
Bu karar sensör 6'nın her koşulda bilgisiz olduğu iddiası değildir.
Üç operation setting kolonu model girdisinde bulunmaz.

## Hazırlanan tablo

`data/processed/fd001/train_FD001_prepared.csv.gz`:

| Rol | Sütunlar |
|---|---|
| Kayıt anahtarları | `unit_number`, `time_in_cycles` |
| Model girdileri | Yukarıdaki 14 sensör; özgün değerler ve sabit sıra |
| Hedef | `RUL`; motorun son çevrimi − mevcut çevrim, tavansız |

Toplam **17 sütun, 20.631 satır, 100 motor**. Motor/çevrim ve RUL sütunları
modelin özellikleri değildir. İleride `X` yalnız `FEATURES` listesinden seçilecek;
tablonun bütün sütunları topluca modele verilmeyecek.

Ham RUL, EDA ile aynı doğrulanmış fonksiyonla hesaplanır. RUL aralığı 0–361'dir.
Motorlar ayrılmadan bu hedefin hesaplanması, tamamlanmış eğitim motorunun kendi
ömründen etiket üretmektir; scaler veya başka bir model ön işlemesi öğrenilmez.
Resmî test geçmişlerine bu hesap uygulanmaz; bu komut yalnız FD001 train okur.

## Çalıştırma ve kontroller

Veri yükleme adımı hazırken repo kökünde:

```bash
source .venv/bin/activate
python src/fd001_preprocessing.py
python -m pytest tests/test_fd001_preprocessing.py -q
```

Bu adımın üretim kodu yalnız temel `requirements.txt` bağımlılıklarını kullanır.
Test için EDA aşamasındaki `pytest` kurulumu kullanılabilir. Eksik ham dosya,
yanlış SHA-256 veya bozuk veri yapısı hata verir; burada otomatik indirme yapılmaz.

Kod, seçilmiş sensörleri ve anahtarları ham girdiyle birebir karşılaştırır.
Kaydedilen tablo tekrar okunup tam eşitlik doğrulanır. Motor başına son RUL'nin
sıfır ve her çevrimde bir azalma olduğu kontrol edilir. CSV kayan nokta değerlerini
koruyacak biçimde yazılır ve `float_precision='round_trip'` ile doğrulanır.
Sabit gzip zamanı aynı girdide aynı çıktı hash'ini üretir.

Sonuçlar: `reports/fd001_preprocessing.json`. Tablo `data/` altında olduğundan
Git'e eklenmez; kod ve doğrulama raporu saklanır. Komut yeniden çalıştırıldığında
bu adımın üretilmiş tablo/raporu yenilenir, ham veri değişmez.

## Bu adımda yapılmayanlar

Scaler fit veya transform; 5-fold ayrımı; hedef tavanı; pencere oluşturma;
yumuşatma; aykırı değer kırpma; satır silme; ek özellik; model eğitimi yoktur.
Bunlardan scaler/cross-validation, RUL tavanı ve pencere uzunluğu modelleme
adımında ele alınacaktır. FD002–FD004 için hazırlık yapılmadı.
