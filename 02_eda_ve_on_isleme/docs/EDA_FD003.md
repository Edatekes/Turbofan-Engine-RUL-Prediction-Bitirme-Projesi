# FD003 EDA bulguları

[Çalıştırılmış notebook](../notebooks/03_eda_fd003.ipynb) · [Ortak karşılaştırma](EDA_KARSILASTIRMA.md)

## Kapsam

Yalnız `train_FD003.txt` okundu; test dosyaları ve resmî RUL etiketleri kullanılmadı. Çalışma koşulu sayısı: **1**; tanımlı arıza modu sayısı: **2**. Model eğitilmedi. Ham veri korunur. Kaynak dosyanın SHA256 değeri `results/eda_fd003/summary.json` içindedir.

## Gerçek veri bulguları

- **100 motor, 24,720 satır**; ömür aralığı 145–525, medyan 220.5 çevrim.
- Eksik hücre: 0; tekrar eden motor/çevrim: 0. Sütun, sonlu değer, sıralama ve kesintisiz çevrim kontrolleri geçti.
- Tüm kümede tam sabit sensörler: sensor_1, sensor_5, sensor_16, sensor_18, sensor_19.
- Sabit olmayan, yalnız iki değer alan sensörler: yok. Bu, otomatik eleme kararı değildir.
- Her koşulun kendi içinde tam sabit kalan sensörler: sensor_1, sensor_5, sensor_16, sensor_18, sensor_19. Koşullar arası farklı değer almaları aşınma bilgisi taşıdıklarını göstermez.
- Erken/geç dönem karşılaştırmasında aynı motor ve koşulda eşleşen çift: **100/100**. İki dönemde de bulunmayan çiftler dışarıda bırakıldı.

## Tek çalışma koşulu

Çalışma ayarlarındaki küçük oynamalardan yapay koşullar türetilmedi. Koşul içi standardizasyon tek grupta yapıldığından, tanımlı sensörlerde Spearman ilişkisini değiştirmez. Sabit ve düşük değişkenlikli sensörler bu küme için değerlendirilmelidir.

## İki arıza modu için yorum sınırı

Motorlar arası RUL korelasyonu dağılımları ve örnek motor eğrileri incelendi. Standart train dosyalarında motor başına açık arıza modu etiketi yoktur. Farklı eğriler veya dağılımlar kesin arıza modu sınıfları olarak etiketlenmedi; her motorda aynı bozulma örüntüsü varsayılmadı.

![Motor ömürleri ve RUL](../results/eda_fd003/02_lifetime_rul.png)

![Motorlar arası farklılık](../results/eda_fd003/09_engine_heterogeneity.png)

## Tekrar çalıştırma ve sonraki adım

Depo kökünden:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute notebooks/03_eda_fd003.ipynb --inplace --ExecutePreprocessor.timeout=300
```

Ortak kod `src/cmapss_eda.py` içindedir. RUL etiketleri train için motorun son çevriminden türetilir; kesilmiş test dizilerine aynı formül uygulanamaz. Z değerleri bütün train verisinden yalnız keşif amacıyla hesaplanır; model ön işleme çıktısı olarak kullanılmaz. Sabit koşul/sensör çiftleri z değerinde NaN kalır.

Motor bazlı eğitim/doğrulama ayrımı pencerelemeden önce yapılmalı; koşul atayıcısı ve ölçekleyici yalnız eğitim motorlarında öğrenilmelidir. RUL, son çevrim, göreli yaş ve motor kimliği tahmin girdisine eklenmemelidir. Sensör listesi, pencere boyutu ve RUL tavanı henüz seçilmedi. Test seti son değerlendirmeye saklanır.

## Çevrim bazlı RUL etiketleri: ek analiz

[Üretim ve şema açıklamaları](RUL_ETIKETLERI.md). Ham etiketler yerel `data/processed/rul_labels/` altında kaydedildi; manifestler `results/rul_labels/` içindedir. Henüz pencere oluşturulmadı.

| Aday tavan | Değişen satır oranı (ham > tavan) | Plato oranı (ham ≥ tavan) | Motorlara eşit ağırlıklı değişim oranı |
|---|---:|---:|---:|
| 100 | 59.1% | 59.5% | 55.1% |
| 125 | 49.0% | 49.4% | 44.0% |
| 150 | 39.0% | 39.4% | 32.9% |

Kontroller: 24,720 etiket, 100 motorda sıfır son etiketi, 24,620/24,620 geçişte birer azalma. Eksik ve negatif etiket yok; kaydedilen dosya yeniden okunarak tam eşleşmesi doğrulandı. Ham RUL aralığı 0–524.

Tavanlar yalnız dağılım karşılaştırmasıdır; hiçbiri seçilmedi ve kaydedilen ham hedefler kırpılmadı. Daha düşük hedef ortalaması daha iyi model anlamına gelmez.

![Ham ve tavanlı RUL adayları](../results/eda_fd003/10_rul_cap_candidates.png)

Koşullara göre medyan ham RUL 123–123 çevrim arasında. Koşul bazında ECDF ve RUL bantlarının koşul içi oranları ayrıca kaydedildi. Benzer medyanlar bütün dağılımların eşit olduğunu kanıtlamaz; gözlenen farklar nedensellik veya kavram kayması olarak yorumlanmadı.

![Koşullara göre ham RUL](../results/eda_fd003/11_condition_rul_distribution.png)
