# 3. Model girdisi

Her pencere tek bir motorun zaman sırasındaki 40 çevrimini içerir. Hedef, pencerenin son çevrimindeki kalan faydalı ömürdür (RUL). Üst sınır 125 çevrimdir. Modele yalnızca sensörler girer. Motor kimliği, çevrim numarası ve hedef ayrı tutulur.

## Deneylere göre girdiler

| Model | Kümeler | Pencere | Eğitim adımı | RUL sınırı | Bir örneğin biçimi |
|---|---|---:|---:|---:|---|
| [CNN](../04_cnn_attention/) | FD001, FD002, FD004 | 40 | 5 | 125 | 40 × 14 veya 40 × 17 |
| [LSTM](../05_lstm_attention/) | FD001, FD002, FD004 | 40 | 5 | 125 | 40 × 14 veya 40 × 17 |
| [GRU](../06_gru/) | FD001, FD002, FD004 | 40 | 5 | 125 | 40 × 14 veya 40 × 17 |
| [SVR](../07_svr/) | FD001, FD002, FD004 | 40 | 1 | 125 | 560 veya 680 özellik |
| [Gradient Boosting](../08_gradient_boosting/) | FD001, FD002, FD004 | 40 | 1 | 125 | 560 veya 680 özellik |
| [CNN–LSTM](../10_cnn_lstm_hibrit/) | FD001, FD002 | 40 | 5 | 125 | 40 × 14 veya 40 × 17 |
| [Sürekli öğrenme](../09_surekli_ogrenme/) | FD001 → FD002 → FD003 → FD004 | 40 | 5 | 125 | 40 × 14 |
| [Sürekli öğrenme 2](../sürekli_ögrenme2/01_temel_yontemler/reports/REPORT.md) | FD001 → FD002 → FD003 → FD004 | 40 | 5 | 125 | 40 × 14 |

Eğitim adımı 5 olduğunda pencere sonları 40, 45, 50… şeklinde ilerler. Adım 1 olduğunda 40, 41, 42… şeklinde ilerler. SVR ve Gradient Boosting bu nedenle aynı motor geçmişinden daha fazla eğitim örneği üretir. Bu iki model her pencereyi en eski çevrimden en yeniye doğru tek bir vektöre dönüştürür. [Genel sonuçlar](../GENEL_SONUCLAR.md) her resmî test motorunun son gözlemindeki hatayı gösterir.

**FD001’de aday pencereler ve eğitim adımı.** CNN, LSTM, GRU ve CNN–LSTM için önce her çevrimde 40 çevrimlik bir aday pencere oluşturulur. Bazı yapılandırmalarda görülen `stride: 1` bu aşamayı belirtir. Eğitim için her motorda yalnızca 40, 45, 50… çevrimlerinde biten pencereler seçilir. Bu nedenle tabloda eğitim adımı 5’tir.

## Sensör sırası ve ölçekleme

| Bağımsız deneyler | Sensör numaraları, girdi sırasıyla |
|---|---|
| FD001 | 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21 |
| FD002 ve FD004 | 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21 |

- **FD001** için sinir ağları sensörleri eğitim motorlarının satırları üzerinden standartlaştırır. SVR, düzleştirmeden sonra 560 özelliğin her birini ayrı standartlaştırır. Gradient Boosting ham sensör değerlerini kullanır.
- **FD002 ve FD004** için üç çalışma ayarıyla altı koşul belirlenir. Her sensör kendi koşulunun ortalaması ve standart sapmasıyla ölçeklenir. SVR, Gradient Boosting ve FD002 hibritleri [ortak koşul dönüşümünü](../02_eda_ve_on_isleme/src/condition_preprocessing.py) kullanır. [Klasik modellerin pencere kodu](../02_eda_ve_on_isleme/src/condition_window_cv.py) dönüşümden sonra 17 sensörü seçer.
- **Sürekli öğrenme 1** dört görev boyunca FD001’in 14 sensörünü ve FD001 eğitim motorlarından öğrenilen sensör ve hedef ölçekleyicilerini kullanır.
- **Sürekli öğrenme 2** aynı 14 sensörü ve FD001 hedef ölçekleyicisini korur. Her görev için sensör ölçekleyicisi yalnızca o görevin ilgili bölmesindeki eğitim motorlarından öğrenilir. FD001 ve FD003’te her sensör ayrı standartlaştırılır. FD002 ve FD004’te her sensör altı çalışma koşulunun her biri için ayrı standartlaştırılır. Önceki görevler değerlendirilirken her görevin kendi sensör ölçekleyicisi kullanılır.

Motorlar pencereleme öncesinde ayrılır. Her iç bölmede dönüşüm yalnızca o bölmenin eğitim motorlarından öğrenilir. Seçilen ayarlarla dış model hazırlanırken dönüşüm yalnızca dış eğitim motorlarından öğrenilir. Doğrulama ve resmî test sırasında ilgili eğitim dönüşümü uygulanır. Resmî testte 40 çevrimden kısa geçmişler ilk gözlem sola tekrarlanarak tamamlanır.

## Eğitim ve doğrulama pencerelerini inceleme

[model_data.py](model_data.py) yalnızca eğitim dosyalarını okur ve beş çevrim adımlı örnekler üretir. FD001 için sensör bazlı standartlaştırma, FD002 ve FD004 için koşula göre ölçekleme uygular. FD003 seçeneği, 21 sensörlü tek koşullu ön işleme çalışmasını incelemek içindir. Sürekli öğrenmenin FD003 girdisi yukarıdaki 14 sensörü kullanır.

FD002, FD003 ve FD004 için kayıtlı dönüşümün eğitim motorları ve ham eğitim satırlarının SHA-256 değeri kontrol edilir. Hedef dönüşümü ve kayıp ağırlıkları her modelin eğitim kodunda tanımlanır.

**Ön koşul** — [Ham veriyi indirdikten](../README.md#kurulum-ve-veriyi-hazırlama) sonra kullanacağınız kümenin ön işlemesini tamamlayın. Aşağıdaki FD002 örneği için depo kökünde `python 02_eda_ve_on_isleme/scripts/fd002/prepare.py` komutunu çalıştırın. `dogrula.py` dört kümeyi de kontrol eder. Bu komuttan önce [dört kümenin hazırlık adımlarını](../02_eda_ve_on_isleme/README.md#yeniden-üretim) tamamlayın.

Depo kökünden örnek bir iç bölmenin boyutlarını görüntüleyin.

```sh
python 03_model_girdisi/model_data.py FD002 --outer 1 --inner 1
```

Python ile kullanmak için `03_model_girdisi` klasöründe çalıştırın.

```python
from model_data import load_fold

sensors, train, valid = load_fold("FD002", outer=1, inner=1)
X_train, y_train = train["X"], train["y"]
X_valid, y_valid = valid["X"], valid["y"]
```

`inner` verilirse iç eğitim ve doğrulama motorları, verilmezse dış eğitim ve değerlendirme motorları döner. Aynı klasörde `python dogrula.py` komutu pencere uçlarını, sensör sayılarını, hedefleri ve motor kapsamını kontrol eder. [Doğrulama özeti](dogrulama.json)
