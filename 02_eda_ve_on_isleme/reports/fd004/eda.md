# FD004 — veri kalitesi, EDA ve ön işleme raporu

## Kısa sonuç

Eğitim 249 motor / 61,249 kayıt; test 248 motor / 41,214 kayıt. Eksik değer, yinelenen motor–çevrim, sıra bozukluğu ve çevrim boşluğu kontrolleri geçti. Hiçbir satır doldurulmadı, silinmedi veya yeniden sıralanmadı.

Altı çalışma koşulu, iki bozulma modu. Standart dosyalarda motor/çevrim bazlı bozulma türü etiketi yok; bu yüzden kümeler arıza sınıfı olarak yorumlanmaz.

40 çevrimden kısa test geçmişi: 16 motor. EDA sabit sensör adayları: sensor_1, sensor_5, sensor_18, sensor_19. Henüz sensör çıkarılmadı; 21 sensör korunuyor.

## 1. Ham veri bütünlüğü

| Bölüm | Satır | Motor | Eksik değer | Tekrar motor/çevrim | Eksik çevrim | Sıra doğru | Kontrol |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 61249 | 249 | 0 | 0 | 0 | True | True |
| test | 41214 | 248 | 0 | 0 | 0 | True | True |

Her dosyada 26 sütun (motor, çevrim, 3 operasyon ayarı, 21 sensör) kontrol edildi. Motor numaraları 1’den başlayıp ardışık; çevrimler her motorda 1’den başlayıp kesintisiz artıyor. Dosya SHA-256 değerleri sabit kaynakla eşleşiyor. Test ve train motor kimlikleri ayrı kimlik alanlarıdır: aynı numara aynı motor anlamına gelmez.

Motor bazındaki bütün kontroller [engine_integrity.csv](../../results/fd004/eda/engine_integrity.csv) içinde; sütun kontrolleri [column_integrity.csv](../../results/fd004/eda/column_integrity.csv) içinde.

## 2. Ömür ve gözlem uzunlukları

| Bölüm | Motor sayısı | En kısa | Medyan | Ortalama | En uzun |
| --- | --- | --- | --- | --- | --- |
| test | 248 | 19 | 153.500 | 166.185 | 486 |
| train | 249 | 128 | 234.000 | 245.980 | 543 |

Eğitim uzunluğu arızaya kadar tam gözlemdir. Test uzunluğu kesilmiş geçmiş olduğundan gerçek motor ömrü değildir. Bu iki dağılımın farklı olması tek başına veri hatası değildir.

| Motor | Gözlenen çevrim |
| --- | --- |
| 10 | 23 |
| 19 | 24 |
| 28 | 20 |
| 46 | 37 |
| 59 | 37 |
| 125 | 21 |
| 141 | 19 |
| 144 | 34 |
| 156 | 28 |
| 164 | 29 |
| 169 | 34 |
| 204 | 19 |
| 225 | 39 |
| 229 | 20 |
| 239 | 28 |
| 246 | 29 |

Kısa motorlar sessizce toplam test değerlendirmesinden çıkarılamaz. Şimdilik yalnız raporlanır; padding uygulanmadı. Resmî testte son gözlem noktası ölçümü ayrı bir değerlendirmedir.

## 3. Operasyon koşulları

K-Means: yalnız operasyon ayarları, eğitim-fit StandardScaler, k=6, n_init=10, seed=42. Koşullar merkezlerin sırasına göre adlandırılır; fiziksel arıza türü değildir.

| Bölüm | Koşul | Kayıt sayısı | Oran | Motor sayısı |
| --- | --- | --- | --- | --- |
| train | 0 | 9238 | 0.151 | 249 |
| train | 1 | 9224 | 0.151 | 249 |
| train | 2 | 9091 | 0.148 | 249 |
| train | 3 | 9139 | 0.149 | 249 |
| train | 4 | 9162 | 0.150 | 249 |
| train | 5 | 15395 | 0.251 | 249 |
| test | 0 | 6054 | 0.147 | 248 |
| test | 1 | 6185 | 0.150 | 248 |
| test | 2 | 6254 | 0.152 | 248 |
| test | 3 | 6107 | 0.148 | 248 |
| test | 4 | 6232 | 0.151 | 248 |
| test | 5 | 10382 | 0.252 | 248 |

| Bölüm | Motor sayısı | En az koşul | En çok koşul | Ortalama geçiş oranı | En az geçiş | En çok geçiş |
| --- | --- | --- | --- | --- | --- | --- |
| test | 248 | 6 | 6 | 0.826 | 11 | 404 |
| train | 249 | 6 | 6 | 0.825 | 105 | 463 |

Motor bazında bütün koşul adetleri/oranları ve geçişler engine_condition_frequencies.csv ile engine_transition_rates.csv içindedir. Geçiş hesabı yalnız aynı motorun ardışık çevrimleri arasındadır.

## 4. Sensör özeti

| Sensör | Genel varyans | En büyük koşul içi varyans | Pearson ham | Spearman ham | Spearman normalize | Motor medyanı | Motor Q25 | Motor Q75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 698.895 | 2.91e-26 | 0.002 | -3.61e-05 | — | — | — | — |
| 2 | 1394.450 | 0.267 | -0.004 | -0.096 | -0.555 | -0.546 | -0.629 | -0.497 |
| 3 | 11271.375 | 44.979 | -0.033 | -0.133 | -0.618 | -0.608 | -0.642 | -0.566 |
| 4 | 14238.841 | 94.700 | -0.046 | -0.170 | -0.687 | -0.715 | -0.753 | -0.675 |
| 5 | 13.125 | 1.26e-29 | 0.002 | 9.91e-04 | — | — | — | — |
| 6 | 29.637 | 5.35e-04 | 0.001 | -0.036 | -0.242 | -0.265 | -0.371 | 0.103 |
| 7 | 21573.444 | 12.027 | -0.001 | -0.021 | -0.121 | 0.351 | -0.822 | 0.480 |
| 8 | 21125.767 | 0.066 | 0.002 | -0.087 | -0.533 | -0.735 | -0.827 | -0.291 |
| 9 | 1.14e+05 | 371.333 | -0.025 | -0.117 | -0.528 | -0.837 | -0.868 | -0.531 |
| 10 | 0.016 | 4.90e-05 | -0.009 | -0.057 | -0.224 | -0.022 | -0.613 | 0.091 |
| 11 | 10.520 | 0.087 | -0.057 | -0.177 | -0.725 | -0.777 | -0.815 | -0.751 |
| 12 | 19176.151 | 10.755 | -0.002 | -0.022 | -0.130 | 0.376 | -0.850 | 0.510 |
| 13 | 16434.423 | 0.076 | 0.002 | -0.401 | -0.533 | -0.734 | -0.827 | -0.301 |
| 14 | 7339.322 | 282.080 | -0.078 | -0.168 | -0.426 | -0.846 | -0.877 | -0.340 |
| 15 | 0.563 | 0.005 | -0.004 | -0.018 | -0.135 | -0.657 | -0.742 | 0.775 |
| 16 | 2.19e-05 | 1.35e-05 | -0.054 | -0.063 | -0.097 | -0.094 | -0.144 | -0.051 |
| 17 | 773.288 | 2.975 | -0.033 | -0.134 | -0.638 | -0.635 | -0.662 | -0.600 |
| 18 | 21161.900 | 0.000 | 0.003 | 6.40e-05 | — | — | — | — |
| 19 | 28.830 | 8.08e-28 | 0.002 | 0.001 | — | — | — | — |
| 20 | 98.730 | 0.064 | 0.003 | 0.011 | 0.068 | 0.365 | -0.472 | 0.450 |
| 21 | 35.553 | 0.023 | 0.003 | 0.012 | 0.069 | 0.357 | -0.467 | 0.462 |

Korelasyonlar eğitim verisindendir. Ham ve 125-tavanlı RUL için Pearson/Spearman, her koşul ve her normalizasyon ayrı CSV tablolarındadır. Buradaki motor medyanı/Q25/Q75, normalize sensörün gerçek RUL ile motor içi Spearman ilişkisidir; motorlar arası değişkenliği gösterir. Sabit sütunların tanımsız korelasyonu sıfır yapılmaz (—).

Düşük genel korelasyon tek başına eleme gerekçesi değildir. Farklı motor örüntüleri ve koşul karışımı ilişkileri maskeleyebilir; yüksek sensörler arası korelasyon da otomatik eleme nedeni değildir. Ablation için model eğitimi gerekir ve bu aşamada yapılmadı.

Aynı sensörde bazı motorlarda pozitif, bazılarında negatif ilişki bulunan örnekler (|r| > 0,3 yalnız betimsel eşiktir; arıza sınıfı çıkarımı yapılmaz):

| Sensör | r > 0.3 motor | r < -0.3 motor | Geçerli motor |
| --- | --- | --- | --- |
| sensor_10 | 1 | 100 | 249 |
| sensor_12 | 139 | 100 | 249 |
| sensor_14 | 39 | 188 | 249 |
| sensor_15 | 100 | 148 | 249 |
| sensor_20 | 142 | 98 | 249 |
| sensor_21 | 143 | 99 | 249 |
| sensor_6 | 39 | 101 | 249 |
| sensor_7 | 138 | 100 | 249 |
| sensor_9 | 23 | 200 | 249 |

## 5. Normalizasyon ve dağılım farkları

FD004: condition-wise z-score ve healthy-baseline ayrı seçeneklerdir. Healthy-baseline her eğitim motorunun ilk 20 çevrimi üzerinden koşul bazlı ortalama ve standart sapmadır; doğrulanmış sağlıklı etiket değildir. Bir koşulda 5’ten az referans satırı varsa işlem hata verir; validation’dan tamamlama yapılmaz. Referans sayıları split_summary.csv ve preprocessor.json dosyalarında görülür. Sayısal sabit ölçekler (<1e-8) 1 yapılır ve işaretlenir.

Koşul içi pozitif doğrusal normalizasyon o koşulun korelasyonunu değiştirmez; koşulların toplamında ilişki değişebilir. Normalizasyondan sonra yüksek korelasyon, bağımsız model başarısı kanıtı değildir.

Normalize train/test farkı en belirgin altı sensör (mutlak ortalama farkı / train std sıralaması):

| Sensör | Ortalama fark / train std | KS istatistiği |
| --- | --- | --- |
| sensor_11 | -0.452 | 0.195 |
| sensor_4 | -0.438 | 0.189 |
| sensor_17 | -0.405 | 0.167 |
| sensor_3 | -0.384 | 0.161 |
| sensor_2 | -0.354 | 0.150 |
| sensor_9 | -0.340 | 0.146 |

KS istatistiği betimseldir; bağımlı çevrimler üzerinden p-değeriyle anlamlılık iddia edilmez. Testin kesilmiş olması yaş dağılımını değiştirir. Test grafikleri sensör/model seçimi için kullanılmaz.

## 6. Model aşamasına hazır ön işleme

40 bağımsız eğitim-fit ön işlemci doğrulandı. Dış 5-fold / iç 3-fold, motor bazlıdır. Her yöntem için 15 inner-training ve 5 outer-training fit vardır. EDA’nın bütün train üzerinde öğrendiği dönüşümler CV girdisi olarak kullanılamaz.

Pencere 40, eğitim/validation/dış değerlendirme adımı 5, RUL tavanı 125. Her çevrim kendi koşuluna göre dönüştürülür; motorun kronolojik sırası bozulmadan pencerelenir. Hedef pencerenin son çevrimindeki RUL’dur. Koşulları ayrı filtreleyip çevrimleri bitiştirmek yasaktır.

Operasyon ayarları FD004 koşul belirleme girdisidir; varsayılan model penceresi 21 sensördür. Model için nihai sensör listesi ayrıca kararlaştırılacak. Hedef standardizasyonu bu aşamada uygulanmadı; model isterse yalnız eğitim motorlarından öğrenilir.

Resmî test RUL dosyası yalnız ayrı etiket bütünlüğü kontrolünde okundu; EDA korelasyonunda ve ön işlemci fitinde kullanılmadı. Model eğitimi, performans ölçümü veya arıza sınıflandırması yapılmadı.

## 7. Smoothing kararı

Bu hazırlıkta smoothing yok. FD001/FD003’te gürültüyü azaltabilir fakat bozulma sinyalini geciktirebilir. FD002/FD004’te ham değerlerin koşullar arası ortalaması farklı rejimleri karıştırır. Gerekirse sonradan ayrı, iç CV ile seçilen bir deney yapılır: motor sınırını aşmayan, yalnız geçmiş/mevcut çevrimi kullanan filtre. Merkezli pencere geleceği kullanır; kullanılmaz. Koşul normalizasyonu sonrasında bile geçiş ve gecikme etkileri kontrol edilmelidir.

## 8. Sade grafikler

![01_engine_lengths](../../results/fd004/eda/01_engine_lengths.png)

![02_operating_settings](../../results/fd004/eda/02_operating_settings.png)

![03_conditions](../../results/fd004/eda/03_conditions.png)

![04_transitions](../../results/fd004/eda/04_transitions.png)

![05_sensor_variances](../../results/fd004/eda/05_sensor_variances.png)

![06_spearman_correlations](../../results/fd004/eda/06_spearman_correlations.png)

![07_before_after_engine1](../../results/fd004/eda/07_before_after_engine1.png)

![08_train_test_normalized](../../results/fd004/eda/08_train_test_normalized.png)

![09_sensor_redundancy](../../results/fd004/eda/09_sensor_redundancy.png)

![10_engine_correlation_spread](../../results/fd004/eda/10_engine_correlation_spread.png)
