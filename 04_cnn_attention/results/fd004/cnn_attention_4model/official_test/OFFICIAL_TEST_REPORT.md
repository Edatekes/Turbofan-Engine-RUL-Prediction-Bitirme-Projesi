# FD004 — Dört CNN deneyinin resmî test sonuçları

Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.
Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.

| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |
|---|---:|---:|---:|---:|
|cnn_flatten|15.369 ± 0.420|11.734 ± 0.245|15.188 ± 0.195|11.127 ± 0.385|
|cnn_self_attention_flatten|15.549 ± 0.467|11.909 ± 0.578|15.612 ± 0.257|11.561 ± 0.476|
|cnn_self_attention_pooling|16.064 ± 0.848|11.863 ± 0.664|17.217 ± 0.862|11.951 ± 0.716|
|cnn_self_attention_last|14.778 ± 0.184|11.076 ± 0.235|14.964 ± 0.084|10.516 ± 0.221|

Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.

Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.

## Koşul bazlı test hataları
Koşul, tahmin edilen son çevrimin çalışma koşuludur. Her motor–koşulun MSEsi önce kendi pencerelerinde hesaplanır; motorlar eşit ağırlıklıdır. Her model ayrı ölçülür, fold skorları seed içinde ortalanır. K-Means merkezlerinin foldlar arası eşleşmesi doğrulanmıştır. Koşullarda motor sayıları ve RUL dağılımları farklı olabileceğinden farklar nedensel etki sayılmaz.

| Model | Koşul | Son gözlem RMSE | Son gözlem MAE |
|---|---|---:|---:|
|cnn_flatten|C1|17.726 ± 0.613|12.558|
|cnn_flatten|C2|16.036 ± 0.518|12.288|
|cnn_flatten|C3|13.206 ± 0.472|9.519|
|cnn_flatten|C4|15.026 ± 0.396|11.837|
|cnn_flatten|C5|12.499 ± 0.769|9.614|
|cnn_flatten|C6|16.739 ± 0.726|13.633|
|cnn_self_attention_flatten|C1|17.485 ± 0.588|12.322|
|cnn_self_attention_flatten|C2|16.648 ± 0.809|12.728|
|cnn_self_attention_flatten|C3|13.011 ± 0.610|9.917|
|cnn_self_attention_flatten|C4|14.986 ± 0.969|11.764|
|cnn_self_attention_flatten|C5|13.506 ± 0.825|10.258|
|cnn_self_attention_flatten|C6|16.804 ± 0.312|13.611|
|cnn_self_attention_pooling|C1|18.288 ± 0.636|12.226|
|cnn_self_attention_pooling|C2|17.853 ± 1.446|13.649|
|cnn_self_attention_pooling|C3|13.792 ± 0.618|10.559|
|cnn_self_attention_pooling|C4|15.804 ± 1.141|11.661|
|cnn_self_attention_pooling|C5|13.658 ± 1.287|9.853|
|cnn_self_attention_pooling|C6|16.608 ± 1.298|12.927|
|cnn_self_attention_last|C1|17.799 ± 0.380|11.968|
|cnn_self_attention_last|C2|15.086 ± 0.783|11.620|
|cnn_self_attention_last|C3|12.130 ± 0.399|9.518|
|cnn_self_attention_last|C4|15.199 ± 0.442|11.249|
|cnn_self_attention_last|C5|12.421 ± 0.337|9.436|
|cnn_self_attention_last|C6|15.476 ± 0.459|12.209|

| Son gözlem koşulu | Motor sayısı (modellerde min–max) |
|---|---:|
|C1|30–30|
|C2|33–33|
|C3|39–39|
|C4|43–43|
|C5|39–39|
|C6|64–64|
