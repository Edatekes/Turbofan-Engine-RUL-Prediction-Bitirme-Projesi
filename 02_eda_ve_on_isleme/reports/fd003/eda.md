# FD003 — veri kalitesi, EDA ve ön işleme raporu

## Kısa sonuç

Eğitim 100 motor / 24,720 kayıt; test 100 motor / 16,596 kayıt. Eksik değer, yinelenen motor–çevrim, sıra bozukluğu ve çevrim boşluğu kontrolleri geçti. Hiçbir satır doldurulmadı, silinmedi veya yeniden sıralanmadı.

Tek çalışma koşulu, iki bozulma modu. Standart dosyalarda motor/çevrim bazlı bozulma türü etiketi yok; bu yüzden kümeler arıza sınıfı olarak yorumlanmaz.

40 çevrimden kısa test geçmişi: 1 motor. EDA sabit sensör adayları: sensor_1, sensor_5, sensor_16, sensor_18, sensor_19. Henüz sensör çıkarılmadı; 21 sensör korunuyor.

## 1. Ham veri bütünlüğü

| Bölüm | Satır | Motor | Eksik değer | Tekrar motor/çevrim | Eksik çevrim | Sıra doğru | Kontrol |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 24720 | 100 | 0 | 0 | 0 | True | True |
| test | 16596 | 100 | 0 | 0 | 0 | True | True |

Her dosyada 26 sütun (motor, çevrim, 3 operasyon ayarı, 21 sensör) kontrol edildi. Motor numaraları 1’den başlayıp ardışık; çevrimler her motorda 1’den başlayıp kesintisiz artıyor. Dosya SHA-256 değerleri sabit kaynakla eşleşiyor. Test ve train motor kimlikleri ayrı kimlik alanlarıdır: aynı numara aynı motor anlamına gelmez.

Motor bazındaki bütün kontroller [engine_integrity.csv](../../results/fd003/eda/engine_integrity.csv) içinde; sütun kontrolleri [column_integrity.csv](../../results/fd003/eda/column_integrity.csv) içinde.

## 2. Ömür ve gözlem uzunlukları

| Bölüm | Motor sayısı | En kısa | Medyan | Ortalama | En uzun |
| --- | --- | --- | --- | --- | --- |
| test | 100 | 38 | 148.000 | 165.960 | 475 |
| train | 100 | 145 | 220.500 | 247.200 | 525 |

Eğitim uzunluğu arızaya kadar tam gözlemdir. Test uzunluğu kesilmiş geçmiş olduğundan gerçek motor ömrü değildir. Bu iki dağılımın farklı olması tek başına veri hatası değildir.

| Motor | Gözlenen çevrim |
| --- | --- |
| 52 | 38 |

Kısa motorlar sessizce toplam test değerlendirmesinden çıkarılamaz. Şimdilik yalnız raporlanır; padding uygulanmadı. Resmî testte son gözlem noktası ölçümü ayrı bir değerlendirmedir.

## 3. Operasyon koşulları

FD003 için K-Means kullanılmadı. Tek koşul etiketi 0 yalnız betimsel tablolama içindir; küçük ayar titreşimleri altı rejim olarak kümelenmedi.

| Bölüm | Koşul | Kayıt sayısı | Oran | Motor sayısı |
| --- | --- | --- | --- | --- |
| train | 0 | 24720 | 1.000 | 100 |
| test | 0 | 16596 | 1.000 | 100 |

| Bölüm | Motor sayısı | En az koşul | En çok koşul | Ortalama geçiş oranı | En az geçiş | En çok geçiş |
| --- | --- | --- | --- | --- | --- | --- |
| test | 100 | 1 | 1 | 0.000 | 0 | 0 |
| train | 100 | 1 | 1 | 0.000 | 0 | 0 |

Motor bazında bütün koşul adetleri/oranları ve geçişler engine_condition_frequencies.csv ile engine_transition_rates.csv içindedir. Geçiş hesabı yalnız aynı motorun ardışık çevrimleri arasındadır.

## 4. Sensör özeti

| Sensör | Genel varyans | En büyük koşul içi varyans | Pearson ham | Spearman ham | Spearman normalize | Motor medyanı | Motor Q25 | Motor Q75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.000 | 0.000 | — | — | — | — | — | — |
| 2 | 0.274 | 0.274 | -0.591 | -0.648 | -0.648 | -0.635 | -0.680 | -0.594 |
| 3 | 46.380 | 46.380 | -0.624 | -0.673 | -0.673 | -0.639 | -0.672 | -0.609 |
| 4 | 95.511 | 95.511 | -0.657 | -0.725 | -0.725 | -0.742 | -0.795 | -0.716 |
| 5 | 1.26e-29 | 1.26e-29 | — | — | — | — | — | — |
| 6 | 3.28e-04 | 3.28e-04 | -0.215 | -0.253 | -0.253 | -0.083 | -0.169 | 0.144 |
| 7 | 11.815 | 11.815 | -0.315 | -0.079 | -0.079 | 0.692 | -0.926 | 0.782 |
| 8 | 0.025 | 0.025 | -0.655 | -0.739 | -0.739 | -0.822 | -0.858 | -0.752 |
| 9 | 399.196 | 399.196 | -0.552 | -0.589 | -0.589 | -0.860 | -0.890 | -0.568 |
| 10 | 1.21e-05 | 1.21e-05 | -0.363 | -0.431 | -0.431 | -0.700 | -0.755 | -0.653 |
| 11 | 0.090 | 0.090 | -0.689 | -0.758 | -0.758 | -0.795 | -0.825 | -0.765 |
| 12 | 10.597 | 10.597 | -0.329 | -0.091 | -0.091 | 0.733 | -0.936 | 0.803 |
| 13 | 0.025 | 0.025 | -0.656 | -0.740 | -0.740 | -0.818 | -0.861 | -0.740 |
| 14 | 272.375 | 272.375 | -0.482 | -0.490 | -0.490 | -0.864 | -0.889 | -0.163 |
| 15 | 0.004 | 0.004 | -0.017 | -0.090 | -0.090 | -0.657 | -0.733 | 0.745 |
| 16 | 3.01e-34 | 3.01e-34 | — | — | — | — | — | — |
| 17 | 3.103 | 3.103 | -0.649 | -0.700 | -0.700 | -0.684 | -0.715 | -0.650 |
| 18 | 0.000 | 0.000 | — | — | — | — | — | — |
| 19 | 0.000 | 0.000 | — | — | — | — | — | — |
| 20 | 0.062 | 0.062 | 0.038 | 0.087 | 0.087 | 0.615 | -0.677 | 0.716 |
| 21 | 0.022 | 0.022 | 0.033 | 0.088 | 0.088 | 0.613 | -0.680 | 0.704 |

Korelasyonlar eğitim verisindendir. Ham ve 125-tavanlı RUL için Pearson/Spearman, her koşul ve her normalizasyon ayrı CSV tablolarındadır. Buradaki motor medyanı/Q25/Q75, normalize sensörün gerçek RUL ile motor içi Spearman ilişkisidir; motorlar arası değişkenliği gösterir. Sabit sütunların tanımsız korelasyonu sıfır yapılmaz (—).

Düşük genel korelasyon tek başına eleme gerekçesi değildir. Farklı motor örüntüleri ve koşul karışımı ilişkileri maskeleyebilir; yüksek sensörler arası korelasyon da otomatik eleme nedeni değildir. Ablation için model eğitimi gerekir ve bu aşamada yapılmadı.

Aynı sensörde bazı motorlarda pozitif, bazılarında negatif ilişki bulunan örnekler (|r| > 0,3 yalnız betimsel eşiktir; arıza sınıfı çıkarımı yapılmaz):

| Sensör | r > 0.3 motor | r < -0.3 motor | Geçerli motor |
| --- | --- | --- | --- |
| sensor_12 | 56 | 44 | 100 |
| sensor_14 | 19 | 74 | 100 |
| sensor_15 | 44 | 56 | 100 |
| sensor_20 | 56 | 44 | 100 |
| sensor_21 | 56 | 44 | 100 |
| sensor_6 | 15 | 6 | 82 |
| sensor_7 | 56 | 44 | 100 |
| sensor_9 | 14 | 81 | 100 |

## 5. Normalizasyon ve dağılım farkları

FD003: StandardScaler yalnız sensörlerde. Pozitif doğrusal standardizasyon Pearson/Spearman korelasyonunu değiştirmez.

Koşul içi pozitif doğrusal normalizasyon o koşulun korelasyonunu değiştirmez; koşulların toplamında ilişki değişebilir. Normalizasyondan sonra yüksek korelasyon, bağımsız model başarısı kanıtı değildir.

Normalize train/test farkı en belirgin altı sensör (mutlak ortalama farkı / train std sıralaması):

| Sensör | Ortalama fark / train std | KS istatistiği |
| --- | --- | --- |
| sensor_11 | -0.416 | 0.169 |
| sensor_4 | -0.399 | 0.167 |
| sensor_9 | -0.392 | 0.191 |
| sensor_17 | -0.378 | 0.155 |
| sensor_2 | -0.363 | 0.148 |
| sensor_3 | -0.363 | 0.154 |

KS istatistiği betimseldir; bağımlı çevrimler üzerinden p-değeriyle anlamlılık iddia edilmez. Testin kesilmiş olması yaş dağılımını değiştirir. Test grafikleri sensör/model seçimi için kullanılmaz.

## 6. Model aşamasına hazır ön işleme

20 bağımsız eğitim-fit ön işlemci doğrulandı. Dış 5-fold / iç 3-fold, motor bazlıdır. Her yöntem için 15 inner-training ve 5 outer-training fit vardır. EDA’nın bütün train üzerinde öğrendiği dönüşümler CV girdisi olarak kullanılamaz.

Pencere 40, eğitim/validation/dış değerlendirme adımı 5, RUL tavanı 125. Her çevrim kendi koşuluna göre dönüştürülür; motorun kronolojik sırası bozulmadan pencerelenir. Hedef pencerenin son çevrimindeki RUL’dur. Koşulları ayrı filtreleyip çevrimleri bitiştirmek yasaktır.

Operasyon ayarları FD004 koşul belirleme girdisidir; varsayılan model penceresi 21 sensördür. Model için nihai sensör listesi ayrıca kararlaştırılacak. Hedef standardizasyonu bu aşamada uygulanmadı; model isterse yalnız eğitim motorlarından öğrenilir.

Resmî test RUL dosyası yalnız ayrı etiket bütünlüğü kontrolünde okundu; EDA korelasyonunda ve ön işlemci fitinde kullanılmadı. Model eğitimi, performans ölçümü veya arıza sınıflandırması yapılmadı.

## 7. Smoothing kararı

Bu hazırlıkta smoothing yok. FD001/FD003’te gürültüyü azaltabilir fakat bozulma sinyalini geciktirebilir. FD002/FD004’te ham değerlerin koşullar arası ortalaması farklı rejimleri karıştırır. Gerekirse sonradan ayrı, iç CV ile seçilen bir deney yapılır: motor sınırını aşmayan, yalnız geçmiş/mevcut çevrimi kullanan filtre. Merkezli pencere geleceği kullanır; kullanılmaz. Koşul normalizasyonu sonrasında bile geçiş ve gecikme etkileri kontrol edilmelidir.

## 8. Sade grafikler

![01_engine_lengths](../../results/fd003/eda/01_engine_lengths.png)

![02_operating_settings](../../results/fd003/eda/02_operating_settings.png)

![03_conditions](../../results/fd003/eda/03_conditions.png)

![04_transitions](../../results/fd003/eda/04_transitions.png)

![05_sensor_variances](../../results/fd003/eda/05_sensor_variances.png)

![06_spearman_correlations](../../results/fd003/eda/06_spearman_correlations.png)

![07_before_after_engine1](../../results/fd003/eda/07_before_after_engine1.png)

![08_train_test_normalized](../../results/fd003/eda/08_train_test_normalized.png)

![09_sensor_redundancy](../../results/fd003/eda/09_sensor_redundancy.png)

![10_engine_correlation_spread](../../results/fd003/eda/10_engine_correlation_spread.png)
