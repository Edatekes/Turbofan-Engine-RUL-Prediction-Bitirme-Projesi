# FD002 — Dört CNN deneyinin resmî test sonuçları

Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.
Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.

| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |
|---|---:|---:|---:|---:|
|cnn_flatten|14.624 ± 0.107|11.375 ± 0.208|16.482 ± 0.127|13.185 ± 0.160|
|cnn_self_attention_flatten|15.003 ± 0.252|11.587 ± 0.251|16.889 ± 0.591|13.383 ± 0.642|
|cnn_self_attention_pooling|18.024 ± 1.673|13.695 ± 1.479|21.770 ± 1.605|17.496 ± 1.580|
|cnn_self_attention_last|14.811 ± 0.244|11.015 ± 0.208|17.078 ± 0.165|13.542 ± 0.221|

Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.

Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.

## Koşul bazlı test hataları
Koşul, tahmin edilen son çevrimin çalışma koşuludur. Her motor–koşulun MSEsi önce kendi pencerelerinde hesaplanır; motorlar eşit ağırlıklıdır. Her model ayrı ölçülür, fold skorları seed içinde ortalanır. K-Means merkezlerinin foldlar arası eşleşmesi doğrulanmıştır. Koşullarda motor sayıları ve RUL dağılımları farklı olabileceğinden farklar nedensel etki sayılmaz.

| Model | Koşul | Son gözlem RMSE | Son gözlem MAE |
|---|---|---:|---:|
|cnn_flatten|C1|13.102 ± 0.250|10.100|
|cnn_flatten|C2|15.093 ± 0.467|11.988|
|cnn_flatten|C3|16.994 ± 0.285|13.409|
|cnn_flatten|C4|12.641 ± 0.267|10.378|
|cnn_flatten|C5|15.364 ± 0.401|11.728|
|cnn_flatten|C6|14.686 ± 0.375|11.265|
|cnn_self_attention_flatten|C1|13.176 ± 0.295|10.216|
|cnn_self_attention_flatten|C2|15.410 ± 0.297|12.240|
|cnn_self_attention_flatten|C3|17.625 ± 0.303|13.763|
|cnn_self_attention_flatten|C4|13.002 ± 0.830|10.645|
|cnn_self_attention_flatten|C5|15.560 ± 0.653|11.831|
|cnn_self_attention_flatten|C6|15.202 ± 0.693|11.468|
|cnn_self_attention_pooling|C1|17.039 ± 2.070|13.209|
|cnn_self_attention_pooling|C2|17.825 ± 1.543|13.762|
|cnn_self_attention_pooling|C3|21.534 ± 2.002|16.232|
|cnn_self_attention_pooling|C4|17.326 ± 2.940|13.827|
|cnn_self_attention_pooling|C5|17.294 ± 1.918|13.158|
|cnn_self_attention_pooling|C6|17.478 ± 1.568|12.968|
|cnn_self_attention_last|C1|12.060 ± 0.501|8.957|
|cnn_self_attention_last|C2|15.999 ± 0.402|11.836|
|cnn_self_attention_last|C3|17.971 ± 0.609|13.991|
|cnn_self_attention_last|C4|12.462 ± 0.474|9.762|
|cnn_self_attention_last|C5|15.431 ± 0.888|11.630|
|cnn_self_attention_last|C6|14.881 ± 0.296|10.834|

| Son gözlem koşulu | Motor sayısı (modellerde min–max) |
|---|---:|
|C1|41–41|
|C2|39–39|
|C3|32–32|
|C4|42–42|
|C5|36–36|
|C6|69–69|
