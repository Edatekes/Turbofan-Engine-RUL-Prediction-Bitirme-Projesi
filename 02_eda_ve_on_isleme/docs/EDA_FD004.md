# FD004 EDA bulguları

[Çalıştırılmış notebook](../notebooks/04_eda_fd004.ipynb) · [Ortak karşılaştırma](EDA_KARSILASTIRMA.md)

## Kapsam

Yalnız `train_FD004.txt` okundu; test dosyaları ve resmî RUL etiketleri kullanılmadı. Çalışma koşulu sayısı: **6**; tanımlı arıza modu sayısı: **2**. Model eğitilmedi. Ham veri korunur. Kaynak dosyanın SHA256 değeri `results/eda_fd004/summary.json` içindedir.

## Gerçek veri bulguları

- **249 motor, 61,249 satır**; ömür aralığı 128–543, medyan 234.0 çevrim.
- Eksik hücre: 0; tekrar eden motor/çevrim: 0. Sütun, sonlu değer, sıralama ve kesintisiz çevrim kontrolleri geçti.
- Tüm kümede tam sabit sensörler: yok.
- Sabit olmayan, yalnız iki değer alan sensörler: sensor_16, sensor_19. Bu, otomatik eleme kararı değildir.
- Her koşulun kendi içinde tam sabit kalan sensörler: sensor_1, sensor_5, sensor_18, sensor_19. Koşullar arası farklı değer almaları aşınma bilgisi taşıdıklarını göstermez.
- Erken/geç dönem karşılaştırmasında aynı motor ve koşulda eşleşen çift: **1491/1494**. İki dönemde de bulunmayan çiftler dışarıda bırakıldı.

## Çoklu çalışma koşulları

Üç çalışma ayarı standartlaştırılarak altı KMeans grubu oluşturuldu; sensörler ve RUL kullanılmadı. Sabit seed 42, n_init 10. En fazla 3.000 satırlık örneklemde silhouette **0.9970**. Bu yüksek ayrım çalışma ayarları içindir; bozulma veya arıza modu başarımı değildir. Merkezler ve grup büyüklükleri `condition_centers.csv` içindedir.

21 sensörün 21 tanesinde koşul ortalamaları arasındaki pay toplam varyansın %50'sini geçiyor. Bu tanımlayıcı ayrıştırma koşulların güçlü etkisini gösterir; nedensel bir ayrıştırma değildir.

Örnek: sensor_11 ile RUL Spearman ilişkisi ham veride **-0.177**, koşul içi z değerlerinde **-0.725**. Koşul başına ayrı ilişkiler de kaydedildi. Koşula göre normalizasyon, motor bazlı doğrulamada ham ön işlemeyle karşılaştırılmalı; bu EDA tek başına nihai yöntemi seçmez.

![Koşul etkisi](../results/eda_fd004/06_conditions.png)

![Ham ve koşul içi ilişkiler](../results/eda_fd004/07_condition_correlations.png)

## İki arıza modu için yorum sınırı

Motorlar arası RUL korelasyonu dağılımları ve örnek motor eğrileri incelendi. Standart train dosyalarında motor başına açık arıza modu etiketi yoktur. Farklı eğriler veya dağılımlar kesin arıza modu sınıfları olarak etiketlenmedi; her motorda aynı bozulma örüntüsü varsayılmadı.

![Motor ömürleri ve RUL](../results/eda_fd004/02_lifetime_rul.png)

![Motorlar arası farklılık](../results/eda_fd004/09_engine_heterogeneity.png)

## Tekrar çalıştırma ve sonraki adım

Depo kökünden:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute notebooks/04_eda_fd004.ipynb --inplace --ExecutePreprocessor.timeout=300
```

Ortak kod `src/cmapss_eda.py` içindedir. RUL etiketleri train için motorun son çevriminden türetilir; kesilmiş test dizilerine aynı formül uygulanamaz. Z değerleri bütün train verisinden yalnız keşif amacıyla hesaplanır; model ön işleme çıktısı olarak kullanılmaz. Sabit koşul/sensör çiftleri z değerinde NaN kalır.

Motor bazlı eğitim/doğrulama ayrımı pencerelemeden önce yapılmalı; koşul atayıcısı ve ölçekleyici yalnız eğitim motorlarında öğrenilmelidir. RUL, son çevrim, göreli yaş ve motor kimliği tahmin girdisine eklenmemelidir. Sensör listesi, pencere boyutu ve RUL tavanı henüz seçilmedi. Test seti son değerlendirmeye saklanır.

## Çevrim bazlı RUL etiketleri: ek analiz

[Üretim ve şema açıklamaları](RUL_ETIKETLERI.md). Ham etiketler yerel `data/processed/rul_labels/` altında kaydedildi; manifestler `results/rul_labels/` içindedir. Henüz pencere oluşturulmadı.

| Aday tavan | Değişen satır oranı (ham > tavan) | Plato oranı (ham ≥ tavan) | Motorlara eşit ağırlıklı değişim oranı |
|---|---:|---:|---:|
| 100 | 58.9% | 59.3% | 55.5% |
| 125 | 48.8% | 49.2% | 44.5% |
| 150 | 38.8% | 39.2% | 33.7% |

Kontroller: 61,249 etiket, 249 motorda sıfır son etiketi, 61,000/61,000 geçişte birer azalma. Eksik ve negatif etiket yok; kaydedilen dosya yeniden okunarak tam eşleşmesi doğrulandı. Ham RUL aralığı 0–542.

Tavanlar yalnız dağılım karşılaştırmasıdır; hiçbiri seçilmedi ve kaydedilen ham hedefler kırpılmadı. Daha düşük hedef ortalaması daha iyi model anlamına gelmez.

![Ham ve tavanlı RUL adayları](../results/eda_fd004/10_rul_cap_candidates.png)

Koşullara göre medyan ham RUL 121–123 çevrim arasında. Koşul bazında ECDF ve RUL bantlarının koşul içi oranları ayrıca kaydedildi. Benzer medyanlar bütün dağılımların eşit olduğunu kanıtlamaz; gözlenen farklar nedensellik veya kavram kayması olarak yorumlanmadı.

![Koşullara göre ham RUL](../results/eda_fd004/11_condition_rul_distribution.png)
