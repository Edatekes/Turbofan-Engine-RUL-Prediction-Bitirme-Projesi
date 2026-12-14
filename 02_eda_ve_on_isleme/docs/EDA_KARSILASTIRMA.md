# C-MAPSS EDA: kümeler arası karşılaştırma

Dört EDA notebook'u gerçek eğitim verileriyle baştan sona çalıştırıldı. Ortak hesaplamalar `src/cmapss_eda.py` içinde, kümeye özel dallar çalışma koşulu yapısına göre uygulanır. Resmî test dosyaları kullanılmadı. Ortak veri yükleyicisi mevcut eğitim dosyalarını da sabit SHA-256 listesine karşı doğrular; kaynak hash’leri her kümenin özetinde kayıtlıdır.

## İnceleme bağlantıları

| Küme | Çalıştırılmış notebook | Bulgular |
|---|---|---|
| FD001 | [Notebook](../notebooks/01_eda_cmapss.ipynb) | [Rapor](EDA_FD001.md) |
| FD002 | [Notebook](../notebooks/02_eda_fd002.ipynb) | [Rapor](EDA_FD002.md) |
| FD003 | [Notebook](../notebooks/03_eda_fd003.ipynb) | [Rapor](EDA_FD003.md) |
| FD004 | [Notebook](../notebooks/04_eda_fd004.ipynb) | [Rapor](EDA_FD004.md) |

[Ortak karşılaştırma notebook'u](../notebooks/05_eda_comparison.ipynb). GitHub'da notebook yüklenmezse bu Markdown raporları ve PNG dosyaları doğrudan görüntülenebilir. Bu adımda notebook, PNG ve CSV çıktıları saklanır.

## Veri özeti

| Küme | Motor | Satır | Medyan ömür | Maksimum ömür | Tam sabit sensör |
|---|---:|---:|---:|---:|---:|
| FD001 | 100 | 20,631 | 199.0 | 362 | 6 |
| FD002 | 260 | 53,759 | 199.0 | 378 | 0 |
| FD003 | 100 | 24,720 | 220.5 | 525 | 5 |
| FD004 | 249 | 61,249 | 234.0 | 543 | 0 |

Dört kümede de eksik değer ve motor/çevrim tekrarı bulunmadı. Çevrim dizileri yükleyicinin doğrulamalarından geçti.

## Kümeye özel sonuçlar

- **FD001:** Tek koşul / tek arıza modu. Altı tam sabit sensör; sensor_6 yalnız iki değer alıyor.
- **FD002:** Altı koşul / tek arıza modu. Tüm kümede sabit sensör yok. Koşul içinde sabit kalan sensörler var; bu nedenle yalnız toplam varyansla özellik seçmek uygun değil. Sensor_11 RUL ilişkisi ham veride yaklaşık −0,170, koşul içi z değerlerinde −0,714.
- **FD003:** Tek koşul / iki arıza modu. Beş tam sabit sensör var; FD001'de sabit olan sensor_10 burada sabit değil. Motor içi ilişkiler ayrıca incelendi. Arıza modu etiketleri türetilmedi.
- **FD004:** Altı koşul / iki arıza modu. Hem koşul etkisi hem motorlar arası farklılıklar incelendi. Tek bir filo korelasyonu aşınmayı özetlemek için yeterli kabul edilmedi.

FD002 ve FD004'te ayarlardan türetilen altı grubun silhouette değeri yaklaşık 0,997. Bu kümelerde 21 sensörün tamamında toplam varyansın %50'den fazlası koşul grup ortalamaları arasında kalıyor. Bu, çalışma rejimlerinin güçlü etkisine işaret eder; nedensel ayrıştırma veya normalizasyonun model başarısını artıracağına dair kanıt değildir. Grupların kimlikleri kümeler arasında otomatik eşlenmez.

Erken/geç dönem karşılaştırması aynı motor ve aynı koşul çiftlerinde yapıldı: FD002'de 1556/1560, FD004'te 1491/1494 çift eşleşti. Eksik çiftler doldurulmadı. Motor içi korelasyon dağılımları raporlandı; satır sayısı yüksek motorların filo istatistiklerini daha fazla etkilemesi ayrıca belirtildi.

![Ham ve koşul içi RUL ilişkileri](../results/eda_comparison/rul_correlation_comparison.png)

## Modelleme kararları

1. Motor bazlı eğitim/doğrulama ayrımı yap; ardından pencereleri üret. Ölçekleyici ve koşul atayıcısını yalnız eğitim motorlarında öğren.
2. Sabit ve az değişkenlikli sensörleri küme ve koşul bazında değerlendir; FD001 listesini aynen diğerlerine uygulama.
3. FD002/FD004'te ham ön işleme ile koşula göre ön işlemeyi doğrulama üzerinde karşılaştır. Buradaki bütün-train z değerlerini model girdisi olarak tekrar kullanma.
4. Pencere boyutu ve RUL tavanını henüz sabitleme; EDA uygun adayları gösterir, en iyiyi seçmez.
5. İki arıza modlu kümelerde motorlar arası farklılıkları incele; dosyada bulunmayan mod etiketlerini kesin bilgi gibi üretme.
6. Sürekli öğrenme için akış sırasını, etiket gecikmesini, güncelleme ve eski koşullarda değerlendirme politikasını ayrıca belirle. Küme farkını doğrudan kavram kayması olarak adlandırma.

Henüz model eğitilmedi, normalizasyon seçilmedi veya sürekli öğrenmenin üstünlüğü iddia edilmedi.

## Tekrar çalıştırma

Repo kökünde sanal ortamı etkinleştirip 01–04 notebook'larını, ardından 05 karşılaştırma notebook'unu çalıştırın. Her birinin başındaki komut kendi çalışma akışını açıklar. Çıktılar aynı adlarla yeniden üretilir. `pytest tests/test_cmapss_eda.py -q` eğitim RUL etiketlerini, koşul standardizasyonunu ve koşul atamasının sensör/RUL'den bağımsızlığını denetler.

## Gerçek veri sonuçları: ham RUL etiketleri

| Küme | Etiket satırı | Motor | Ham RUL aralığı | Eksik | Negatif |
|---|---:|---:|---:|---:|---:|
| FD001 | 20,631 | 100 | 0–361 | 0 | 0 |
| FD002 | 53,759 | 260 | 0–377 | 0 | 0 |
| FD003 | 24,720 | 100 | 0–524 | 0 | 0 |
| FD004 | 61,249 | 249 | 0–542 | 0 | 0 |

Toplam 160.359 satır ve 709 motor. Her motorun son etiketi sıfır, her motor içi geçişte ham RUL bir azalıyor. Kaydedilen dosyalar yeniden okunarak doğrulandı. Kaynak dosyaların SHA256 değerleri önceki EDA kayıtlarıyla aynı; ham dosyalar değişmedi.

Aşağıdaki yüzdeler yalnız tavanla **değişen** satırları sayar (`ham RUL > tavan`); plato oranları ayrı tablolardadır:

| Küme | Tavan 100 | Tavan 125 | Tavan 150 |
|---|---:|---:|---:|
| FD001 | 51.0% | 38.9% | 27.2% |
| FD002 | 51.2% | 39.1% | 27.3% |
| FD003 | 59.1% | 49.0% | 39.0% |
| FD004 | 58.9% | 48.8% | 38.8% |

Hiçbir tavan seçilmedi. Pencere oluşturulmadı. [Ayrıntılı RUL etiket açıklaması](RUL_ETIKETLERI.md).

![Aday tavan karşılaştırması](../results/eda_comparison/rul_cap_comparison.png)
