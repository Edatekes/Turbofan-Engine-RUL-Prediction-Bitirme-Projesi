# Genel deney sonuçları

## Bağımsız model deneyleri

Her hücrede sırasıyla **RMSE / MAE** yer alır. Her iki ölçü de çevrim cinsindendir ve düşük değer daha küçük tahmin hatasını gösterir. Her resmî test motorunun son gözleminde tek tahmin değerlendirilir. Gerçek kalan ömür 125 çevrimle sınırlandırılır.

| Model | FD001 · 100 motor | FD002 · 259 motor | FD004 · 248 motor |
|---|---:|---:|---:|
| CNN → Flatten | 13,965 / 10,566 | 14,624 / 11,375 | 15,369 / 11,734 |
| CNN → Self-attention + Flatten | 14,806 / 11,294 | 15,003 / 11,587 | 15,549 / 11,909 |
| CNN → Self-attention + Attention pooling | 18,289 / 13,312 | 18,024 / 13,695 | 16,064 / 11,863 |
| CNN → Self-attention + son konum | 14,018 / 10,316 | 14,811 / 11,015 | 14,778 / 11,076 |
| LSTM → Flatten | 13,426 / 9,968 | 13,786 / 10,527 | 14,153 / 10,547 |
| LSTM → Self-attention + Flatten | 13,711 / 10,355 | 13,894 / 10,545 | 16,564 / 12,893 |
| LSTM → Self-attention + Attention pooling | 13,798 / 10,070 | 14,914 / 11,095 | 14,727 / 10,800 |
| LSTM → Self-attention + son konum | 12,910 / 9,453 | 13,428 / 9,999 | 14,086 / 10,350 |
| GRU | 14,148 / 10,375 | 13,808 / 10,210 | 13,879 / 10,174 |
| SVR | 13,426 / 9,993 | 14,205 / 10,484 | 13,796 / 10,263 |
| Gradient Boosting | 14,279 / 10,517 | 15,556 / 12,163 | 17,640 / 13,181 |
| Sıralı CNN–LSTM | 19,394 / 14,469 | 19,064 / 15,237 | Kapsam dışı |
| Paralel CNN–LSTM | 24,097 / 18,703 | 23,210 / 19,241 | Kapsam dışı |
| Paralel + FRM | 24,765 / 19,904 | 23,315 / 19,355 | Kapsam dışı |
| Paralel + CBAM | 25,392 / 20,985 | 23,178 / 19,156 | Kapsam dışı |

FD003 her iki sürekli öğrenme deneyinde de üçüncü görevdir. Dört CNN–LSTM hibritinin bağımsız deney kapsamı FD001 ve FD002’dir.

Tablo ortalama skorları gösterir. Sinir ağlarında önce her eğitim tohumu için beş dış modelin skorları, sonra beş tohumun sonuçları ortalanır. SVR ve Gradient Boosting’de ortalama beş dış model üzerinden alınır. Ayrıntılı raporlardaki ± değerleri de sırasıyla tohumlar veya dış modeller arasındaki örnek standart sapmayı gösterir.

FD002 ve FD004’te SVR ve Gradient Boosting, CNN/LSTM ile aynı 17 sensörü ve çalışma koşuluna göre ölçeklemeyi kullanır. Klasik modellerin eğitim pencereleri bir çevrim adımla ilerler.

FD002’de dört CNN–LSTM hibriti, CNN, LSTM ve GRU ile aynı 17 sensörü ve altı çalışma koşuluna göre sensör ölçeklemesini kullanır.

[Ayrıntılı CNN sonuçları](04_cnn_attention/reports/cnn_attention_official_tests.md) · [LSTM sonuçları](05_lstm_attention/README.md) · [GRU](06_gru/README.md) · [SVR](07_svr/results/COMPARISON.md) · [Gradient Boosting](08_gradient_boosting/results/COMPARISON.md) · [FD001 hibritleri](10_cnn_lstm_hibrit/fd001/REPORT.md) · [FD002 hibritleri](10_cnn_lstm_hibrit/fd002/COMPARISON.md)

## Sürekli öğrenme

### Sürekli öğrenme 1 — Sabit FD001 ölçekleyicileri

Altı yöntem aynı FD001 başlangıç modellerinden hareketle FD002, FD003 ve FD004 görevlerini sırayla öğrenir. Aşağıdaki **RMSE / MAE** değerleri, zincirin sonunda her kümenin resmî test motorlarının son gözlemindeki hatayı gösterir. İlk üç sütun, sonraki görevleri öğrendikten sonra önceki görevlerde korunan performansı da yansıtır.

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01 · Ardışık ince ayar | 15,893 / 12,642 | 45,096 / 38,645 | 19,395 / 15,613 | 44,295 / 38,368 |
| CL02 · Çevrimiçi EWC | 15,035 / 11,568 | 44,506 / 38,270 | 17,351 / 13,755 | 43,909 / 38,296 |
| CL03 · Eşit olasılıklı replay | 14,075 / 10,133 | 43,772 / 37,907 | 14,913 / 10,832 | 43,137 / 37,991 |
| CL04 · EWC + eşit olasılıklı replay | 14,064 / 10,137 | 43,732 / 37,899 | 15,296 / 11,156 | 43,166 / 38,046 |
| CL06 · Tahmin hatasına göre öncelikli replay | 13,997 / 10,164 | 43,679 / 37,899 | 14,904 / 10,969 | 43,124 / 38,050 |
| CL07 · Unutmaya göre öncelikli replay | 14,581 / 10,677 | 43,335 / 37,867 | 15,361 / 11,388 | 43,006 / 38,227 |

Örneğin son aşamada FD001 RMSE’si ardışık ince ayarda 15,893, eşit olasılıklı replay ile 14,075 çevrimdir. Aşama bazlı unutma hesabında aynı iki yöntemin FD001 hata artışı sırasıyla 2,003 ve 0,383 çevrimdir. [Resmî test ve unutma tabloları](09_surekli_ogrenme/03_resmi_test/reports/REPORT.md)

### Sürekli öğrenme 2 — Göreve özgü sensör ölçekleme

İlk üç yöntem aynı FD001 başlangıç modelleriyle FD001 → FD002 → FD003 → FD004 sırasını izler. Her görev kendi sensör ölçekleyicisini kullanır. FD001’de öğrenilen hedef ölçekleyicisi dört görev boyunca sabit kalır.

Tablo, FD004 eğitimi tamamlandıktan sonra her kümenin resmî test motorlarının son gözleminde ölçülen **RMSE / MAE** değerlerini çevrim cinsinden gösterir. Her hücre beş dış bölme ve beş tohumla elde edilen 25 zincirin ortalamasıdır.

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01 · Ardışık ince ayar | 15,021 / 11,034 | 15,588 / 11,354 | 14,051 / 10,694 | 16,269 / 12,455 |
| CL02 · Çevrimiçi EWC | 15,062 / 11,082 | 15,604 / 11,341 | 14,092 / 10,714 | 16,270 / 12,414 |
| CL03 · Eşit olasılıklı replay | 14,249 / 10,179 | 15,507 / 11,116 | 13,650 / 10,359 | 15,546 / 11,815 |

[Resmî test ve unutma tabloları](sürekli_ögrenme2/02_resmi_test/reports/REPORT.md) · [İki ölçekleme yönteminin karşılaştırması](sürekli_ögrenme2/02_resmi_test/reports/COMPARISON.md)
