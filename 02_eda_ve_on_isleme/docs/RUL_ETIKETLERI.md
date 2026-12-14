# Eğitim RUL etiketleri

## Bu adımın kapsamı

Dört C-MAPSS **eğitim** dosyasının her motor/çevrim satırı için ham kalan ömür etiketi oluşturulur. Eğitim motorları arızaya kadar izlendiği için:

```text
RUL = aynı motorun en büyük çevrimi − mevcut çevrim
```

Örneğin 4 çevrimlik bir eğitim motorunun etiketleri sırayla 3, 2, 1, 0'dır. Tek çevrimlik motorun etiketi 0 olur. Motorlar arasında ömür bilgisi karıştırılmaz. Farklı alt kümelerdeki aynı motor kimlikleri aynı fiziksel motor anlamına gelmez; kümeler birleştirilirse `subset` de birleşim anahtarına eklenmelidir.

Resmî test dizileri arızadan önce kesildiğinden bu formül onlara uygulanamaz. Bu işlem `test_FD00x.txt` ve `RUL_FD00x.txt` dosyalarını okumaz. Test etiketleri daha sonraki nihai değerlendirme aşamasına bırakılır.

## Üretim ve kayıt

Depo kökünde:

```bash
source .venv/bin/activate
python src/rul_labels.py
# Yalnız bir küme için:
python src/rul_labels.py --subsets FD002
```

Ham dosyalar `data/raw/CMAPSSData/` altında bulunmalıdır. Eksik girdide komut açık hata verir; ham veri edinimi mevcut veri yükleyicisinden ayrı yürütülür. Özel veri ve çıktı dizinleri `--data-dir`, `--output-dir`, `--report-dir` ile belirtilebilir.

Üretilen dosyalar:

```text
data/processed/rul_labels/train_FD001_rul.csv.gz
data/processed/rul_labels/train_FD002_rul.csv.gz
data/processed/rul_labels/train_FD003_rul.csv.gz
data/processed/rul_labels/train_FD004_rul.csv.gz
results/rul_labels/train_FD00x_manifest.json
```

Etiket dosyaları üç int64 sütun içerir: `unit_number`, `time_in_cycles`, `RUL`. Ham sensörleri kopyalamaz; ölçekleme, sensör eleme, koşul standardizasyonu veya eğitim/doğrulama ayrımı yapmaz. Ham etiketler kırpılmaz. Mevcut hatalı RUL değerleri sessizce değiştirilmez.

Sıkıştırılmış işlenmiş veriler mevcut `.gitignore` kuralı nedeniyle GitHub'a gönderilmez. Üretim kodu, notebook çıktıları, özet tablolar ve manifestler depoda bulunur. Manifest kaynak ve çıktı SHA256 değerlerini, şemayı ve doğrulama sonuçlarını içerir. Sabit gzip metaverisi sayesinde değişmeyen girdilerde tekrar üretim aynı dosya özetini verir. Dosya yeniden okunarak üretilen etiketlerle tam eşleşmesi denetlenir.

```python
import pandas as pd
labels = pd.read_csv('data/processed/rul_labels/train_FD001_rul.csv.gz')
# İleride sensörlerle birleştirirken iki anahtar birlikte kullanılmalı:
# labeled = sensors.merge(labels, on=['unit_number', 'time_in_cycles'],
#                         how='left', validate='one_to_one')
```

Bu birleştirme sonrasında eksik hedef bulunmadığı ayrıca kontrol edilmelidir. `RUL` hedef değişkendir; model girdisi değildir. Son çevrim ve göreli yaş da girdi olarak kullanılmamalıdır.

## Etiket doğrulamaları

- Motor ve çevrim kimlikleri pozitif tam sayı; satırlar sıralı ve motor içinde çevrimler 1'den başlayarak kesintisiz olmalı.
- Motor/çevrim çiftleri tekrarlanmamalı.
- Etiketler formülle bire bir eşleşmeli; eksik veya negatif değer olmamalı.
- Her motorun son etiketi 0 olmalı.
- Motor içindeki her geçişte ham RUL tam 1 azalmalı. Beklenen geçiş sayısı `satır sayısı − motor sayısı`.
- Kaydedilen dosyanın satırları, sütunları, sırası ve veri türleri yeniden okumada eşleşmeli.

Doğrulayıcı yalnız ham etiketi kabul eder; tavan uygulanmış hedefin plato bölgesi ham RUL kontrolünden geçmez. Testler: `pytest tests/ -q`.

## EDA'ya eklenen analiz

Her kümenin notebook'unda ayrı RUL etiket bölümü bulunur:

1. Ham etiket doğrulama tablosu.
2. Ham ve **100, 125, 150 çevrimlik aday tavanlar** için dağılımlar ve örnek motor hedef eğrisi.
3. Tavanla değişen etiket oranı (`ham > tavan`) ve tavan platosundaki oran (`ham ≥ tavan`). Bunlar farklıdır; tam tavana eşit değer değişmez ama platodadır.
4. Uzun motorların satır ağırlığını görmek için hem satır bazlı hem motorlara eşit ağırlıklı değişim oranı.
5. Çalışma koşuluna göre RUL özetleri, ECDF ve koşul içinde toplamı 1 olan RUL bant oranları.

Koşul karşılaştırması bazı rejimlerin belirli ömür dönemlerinde daha sık görülüp görülmediğini araştırır. Birlikte görülme nedensellik veya çalışma rejimi etkisinin kesin ayrıştırılması anlamına gelmez. Tek koşullu kümelerde yalnız bir dağılım vardır. Koşul numaraları kümeler arasında otomatik eşlenmez.

**Henüz bir tavan seçilmedi.** Düşük tavanın hedef dağılımını daraltması, daha iyi tahmin veya daha iyi fiziksel model anlamına gelmez. Seçim motor bazlı doğrulama deneylerinde ele alınmalıdır. Tavan, sentetik etiket belirsizliği veya sensörlerin bozulma başlangıcı için kanıt olarak yorumlanmamalıdır.

## Pencere ve sürekli öğrenme sınırı

**Pencere oluşturulmadı.** Notebook'lardaki eski `window_availability.csv` dosyaları yalnız olası pencere sayısı hesabıdır; pencere verisi değildir. Motor bazlı eğitim/doğrulama ayrımı ve ön işleme kararları sonraki adımdır.

Ham RUL, motorun tamamlanmış ömründen geriye dönük hesaplanır. Simüle edilen canlı akışta her çevrimde otomatik olarak bilinen bir etiket değildir. Sürekli öğrenme tasarımında gerçek etiketin ne zaman erişilebilir olacağı ve hangi güncellemelerde kullanılabileceği ayrıca tanımlanmalıdır.

## Gerçek veri sonuçları

| Küme | Etiket satırı | Motor | Ham RUL aralığı | Eksik | Negatif |
|---|---:|---:|---:|---:|---:|
| FD001 | 20,631 | 100 | 0–361 | 0 | 0 |
| FD002 | 53,759 | 260 | 0–377 | 0 | 0 |
| FD003 | 24,720 | 100 | 0–524 | 0 | 0 |
| FD004 | 61,249 | 249 | 0–542 | 0 | 0 |

Aday tavanla değişen satır oranları:

| Küme | Tavan 100 | Tavan 125 | Tavan 150 |
|---|---:|---:|---:|
| FD001 | 51.0% | 38.9% | 27.2% |
| FD002 | 51.2% | 39.1% | 27.3% |
| FD003 | 59.1% | 49.0% | 39.0% |
| FD004 | 58.9% | 48.8% | 38.8% |

Ham hedefler korunmuştur; tavan seçilmemiştir. [Ortak karşılaştırma](EDA_KARSILASTIRMA.md).
