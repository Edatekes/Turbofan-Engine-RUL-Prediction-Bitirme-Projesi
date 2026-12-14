# Altı sürekli öğrenme yöntemi — resmî test değerlendirmesi

Yeni eğitim yapılmadı. Önceden eğitilmiş dış-fold modelleri ve her zincirin dondurulmuş Task 1 scaler’ları kullanıldı. Her yöntem için 25 zincir, dört görev aşamasında ayrı değerlendirildi. İç-fold modelleri kullanılmadı; test üzerinden ayar/epoch seçilmedi.

## Veri ve skor kuralları

14 sensör: [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]. Pencere 40, RUL tavanı 125. Tahminler ters standardize edildi; negatif veya 125 üstü tahminler kırpılmadı. FD002/FD004 için koşul normalizasyonu eklenmedi; eğitimdeki FD001 scaler aynen korundu.

`official_last`: Her motorun son gözlemine tek tahmin. 40 çevrimden kısa geçmiş ilk normalize gözlemle soldan dolduruldu. `stride5`: 40,45,50,… bitişli pencereler; son pencere bu ızgarada değilse eklenmedi. Kısa motorlar yalnız official_last kapsamındadır.

Her zincirde önce motor içi hata ortalaması, ardından motorlar arasında eşit ağırlık kullanıldı. RMSE, motor MSE ortalamasının kareköküdür. Beş fold skoru tohum içinde ortalandı; tablolarda beş tohum ortalaması ± örnek standart sapma verilir. Bu bir tahmin ensemble skoru değildir.

## Veri kapsamı

| Küme | Motor | Kısa geçmiş | Stride5 pencere |
|---|---:|---:|---:|
| FD001 | 100 | 4 | 1881 |
| FD002 | 259 | 12 | 4895 |
| FD003 | 100 | 1 | 2577 |
| FD004 | 248 | 16 | 6445 |

## Son aşama — official_last

| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
|---|---:|---:|---:|---:|
| CL01_finetuning | 15.893 ± 0.996 | 45.096 ± 1.693 | 19.395 ± 0.942 | 44.295 ± 0.790 |
| CL02_online_ewc | 15.035 ± 0.845 | 44.506 ± 1.139 | 17.351 ± 2.083 | 43.909 ± 0.487 |
| CL03_uniform_replay | 14.075 ± 0.285 | 43.772 ± 0.187 | 14.913 ± 0.704 | 43.137 ± 0.146 |
| CL04_ewc_uniform_replay | 14.064 ± 0.222 | 43.732 ± 0.168 | 15.296 ± 0.982 | 43.166 ± 0.097 |
| CL06_residual_priority_replay | 13.997 ± 0.239 | 43.679 ± 0.195 | 14.904 ± 0.786 | 43.124 ± 0.128 |
| CL07_forgetting_priority_replay | 14.581 ± 0.440 | 43.335 ± 0.166 | 15.361 ± 0.777 | 43.006 ± 0.103 |

### MAE

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01_finetuning | 12.642 ± 1.222 | 38.645 ± 1.202 | 15.613 ± 0.935 | 38.368 ± 0.220 |
| CL02_online_ewc | 11.568 ± 1.040 | 38.270 ± 0.944 | 13.755 ± 1.870 | 38.296 ± 0.177 |
| CL03_uniform_replay | 10.133 ± 0.272 | 37.907 ± 0.176 | 10.832 ± 0.577 | 37.991 ± 0.101 |
| CL04_ewc_uniform_replay | 10.137 ± 0.216 | 37.899 ± 0.155 | 11.156 ± 0.755 | 38.046 ± 0.117 |
| CL06_residual_priority_replay | 10.164 ± 0.252 | 37.899 ± 0.170 | 10.969 ± 0.462 | 38.050 ± 0.075 |
| CL07_forgetting_priority_replay | 10.677 ± 0.467 | 37.867 ± 0.169 | 11.388 ± 0.550 | 38.227 ± 0.133 |

### Küme bazlı unutma — official_last

| Yöntem | FD001 ΔRMSE | FD002 ΔRMSE | FD003 ΔRMSE | FD004 |
|---|---:|---:|---:|---|
| CL01_finetuning | 2.003 ± 0.868 | 1.205 ± 1.010 | 2.927 ± 1.602 | Uygulanamaz |
| CL02_online_ewc | 1.173 ± 0.774 | 0.991 ± 0.475 | 2.913 ± 1.878 | Uygulanamaz |
| CL03_uniform_replay | 0.383 ± 0.155 | 0.696 ± 0.175 | 0.246 ± 0.074 | Uygulanamaz |
| CL04_ewc_uniform_replay | 0.336 ± 0.209 | 0.639 ± 0.151 | 0.303 ± 0.233 | Uygulanamaz |
| CL06_residual_priority_replay | 0.328 ± 0.169 | 0.603 ± 0.261 | 0.201 ± 0.179 | Uygulanamaz |
| CL07_forgetting_priority_replay | 0.861 ± 0.346 | 0.287 ± 0.124 | 0.561 ± 0.199 | Uygulanamaz |

## Son aşama — stride5

| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
|---|---:|---:|---:|---:|
| CL01_finetuning | 18.420 ± 2.032 | 38.930 ± 1.311 | 18.925 ± 1.969 | 39.871 ± 1.148 |
| CL02_online_ewc | 16.312 ± 1.614 | 38.799 ± 1.286 | 16.395 ± 1.758 | 39.881 ± 1.239 |
| CL03_uniform_replay | 14.746 ± 0.305 | 37.440 ± 0.381 | 14.568 ± 0.304 | 38.785 ± 0.397 |
| CL04_ewc_uniform_replay | 14.720 ± 0.345 | 37.598 ± 0.386 | 14.651 ± 0.311 | 38.964 ± 0.427 |
| CL06_residual_priority_replay | 14.871 ± 0.332 | 37.760 ± 0.446 | 14.755 ± 0.287 | 39.155 ± 0.426 |
| CL07_forgetting_priority_replay | 15.598 ± 0.771 | 39.143 ± 0.584 | 15.517 ± 0.890 | 40.649 ± 0.674 |

### MAE

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01_finetuning | 15.957 ± 2.200 | 34.999 ± 0.789 | 16.505 ± 2.293 | 36.447 ± 0.885 |
| CL02_online_ewc | 13.552 ± 1.885 | 35.145 ± 0.903 | 13.498 ± 2.281 | 36.757 ± 0.951 |
| CL03_uniform_replay | 11.575 ± 0.395 | 34.434 ± 0.360 | 10.986 ± 0.399 | 36.333 ± 0.375 |
| CL04_ewc_uniform_replay | 11.555 ± 0.420 | 34.588 ± 0.364 | 10.958 ± 0.290 | 36.505 ± 0.402 |
| CL06_residual_priority_replay | 11.883 ± 0.339 | 34.748 ± 0.421 | 11.457 ± 0.286 | 36.692 ± 0.406 |
| CL07_forgetting_priority_replay | 12.429 ± 0.796 | 36.101 ± 0.564 | 12.038 ± 1.140 | 38.151 ± 0.645 |

### Küme bazlı unutma — stride5

| Yöntem | FD001 ΔRMSE | FD002 ΔRMSE | FD003 ΔRMSE | FD004 |
|---|---:|---:|---:|---|
| CL01_finetuning | 3.932 ± 2.100 | 1.200 ± 1.066 | 3.297 ± 2.138 | Uygulanamaz |
| CL02_online_ewc | 1.932 ± 1.734 | 0.512 ± 0.526 | 1.856 ± 1.650 | Uygulanamaz |
| CL03_uniform_replay | 0.511 ± 0.191 | 0.014 ± 0.031 | 0.183 ± 0.070 | Uygulanamaz |
| CL04_ewc_uniform_replay | 0.498 ± 0.179 | 0.038 ± 0.085 | 0.080 ± 0.077 | Uygulanamaz |
| CL06_residual_priority_replay | 0.627 ± 0.191 | 0.000 ± 0.000 | 0.247 ± 0.070 | Uygulanamaz |
| CL07_forgetting_priority_replay | 1.449 ± 0.624 | 0.103 ± 0.217 | 1.013 ± 0.484 | Uygulanamaz |

## Unutma ve yorumlama

Unutma her zincirde, kümenin ilk öğrenildiği aşamadan mevcut aşamaya kadar önceki en iyi RMSE’ye göre artışın pozitif kısmıdır. Sonra fold/tohum ortalamaları alınır. İlk öğrenme aşamasında tanımlı değildir. FD004 son görev olduğundan sonraki bir aşama bulunmaz; unutması sıfır diye sunulmaz. BWT ayrıca kendi öğrenme aşamasına göre işaretli iyileşme olarak CSV dosyalarına yazılmıştır.

Düşük unutma tek başına başarılı öğrenme değildir: özellikle FD002/FD004 yüksek RMSE ile birlikte değerlendirilmelidir. Bu deneyler FD001 scaler’ını sabit taşıdığından çok koşullu veri kümelerindeki ölçek kayması korunmuştur. Test sonucuna göre modelde değişiklik yapılmadı. Resmî veri kümeleri geçmiş statik deneylerde incelendiğinden bunlar proje genelinde hiç görülmemiş testler olarak sunulmaz.

## Koşul bazlı analiz

FD002/FD004 koşulları üç operasyonel değişkenle belirlenir. Operasyon scaler’ı ve altı kümeli K-Means yalnız ilgili dış-fold eğitim motorlarına fit edilir. Bunlar sadece hata gruplaması içindir. Pencerenin koşulu son çevrimin koşuludur; pencere içindeki tüm çevrimlerin aynı koşulda olduğu iddia edilmez. Her koşulda motor dengeli RMSE/MAE hesaplanır; motor ve pencere sayıları condition_chain_scores.csv dosyasındadır.

Tüm aşamalar, MAE, tohum dağılımları ve BWT: summary.csv, seed_scores.csv ve chain_scores_and_forgetting.csv. Her yöntemin her küme tahminleri results/<yöntem>/fold_<n>/seed_<n>/FD00x altında tutulur.

### FD002: son aşama, son gözlem koşul RMSE

| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| CL01_finetuning | 46.137 | 39.615 | 46.397 | 46.492 | 39.301 | 48.518 |
| CL02_online_ewc | 45.448 | 38.661 | 45.990 | 45.738 | 39.427 | 47.864 |
| CL03_uniform_replay | 44.445 | 36.648 | 45.150 | 44.661 | 39.651 | 47.732 |
| CL04_ewc_uniform_replay | 44.434 | 36.755 | 45.041 | 44.616 | 39.675 | 47.619 |
| CL06_residual_priority_replay | 44.296 | 36.619 | 45.046 | 44.788 | 39.638 | 47.489 |
| CL07_forgetting_priority_replay | 43.927 | 36.411 | 44.739 | 44.613 | 39.564 | 46.862 |

### FD004: son aşama, son gözlem koşul RMSE

| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| CL01_finetuning | 43.790 | 47.304 | 44.588 | 45.861 | 46.029 | 40.384 |
| CL02_online_ewc | 43.207 | 46.864 | 44.546 | 45.052 | 45.369 | 40.396 |
| CL03_uniform_replay | 42.735 | 46.123 | 44.808 | 43.752 | 43.783 | 39.742 |
| CL04_ewc_uniform_replay | 42.739 | 46.030 | 44.819 | 43.822 | 43.786 | 39.856 |
| CL06_residual_priority_replay | 42.829 | 46.067 | 44.798 | 43.573 | 43.709 | 39.860 |
| CL07_forgetting_priority_replay | 42.542 | 45.923 | 44.173 | 43.580 | 43.510 | 40.150 |

## Bulguların kısa yorumu

- Replay içeren yöntemler FD001 ve FD003'te sade fine-tuning'e göre daha düşük son hata ve daha az unutma gösteriyor.
- Son gözlem kapsamında CL06'nın FD001/FD003 ortalama RMSE'si 13.997/14.904; CL03'ün 14.075/14.913. Bu küçük farklar tohum değişkenliği yanında kesin üstünlük kanıtı değildir.
- CL07 son gözlemde FD002/FD004'te en düşük ortalamaya sahip olsa da stride5'te CL03'ten daha kötü. Tek bir yöntem bütün değerlendirme kapsamlarında üstün değil.
- FD002/FD004 son gözlem RMSE'si tüm yöntemlerde yaklaşık 43–45 çevrim. Replay unutmayı sınırlasa da bu kümelerdeki öğrenme sorununu çözmüş görünmüyor. Dondurulmuş FD001 normalizasyonu olası bir etkendir; bu test tek başına nedenselliği kanıtlamaz.
- Fold modelleri aynı resmî test motorlarında değerlendirilmiştir; 25 skor 25 bağımsız test kümesi değildir. Verilen standart sapma tohumlar arası değişkenliktir, güven aralığı değildir.

