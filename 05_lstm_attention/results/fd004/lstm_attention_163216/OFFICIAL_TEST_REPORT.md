# FD004 — Dört LSTM deneyinin resmî test sonuçları

Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.
Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.


| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |
|---|---:|---:|---:|---:|
|lstm_flatten|14.153 ± 0.181|10.547 ± 0.242|14.210 ± 0.135|10.205 ± 0.366|
|lstm_self_attention_flatten|16.564 ± 5.116|12.893 ± 4.742|16.120 ± 4.350|12.312 ± 4.686|
|lstm_self_attention_pooling|14.727 ± 0.537|10.800 ± 0.417|15.214 ± 0.487|10.530 ± 0.642|
|lstm_self_attention_last|14.086 ± 0.537|10.350 ± 0.401|14.139 ± 0.367|9.982 ± 0.283|

Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.

Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.

## Koşul bazlı test hataları
Koşul, tahmin edilen son çevrimin çalışma koşuludur. Her motor–koşulun MSEsi önce kendi pencerelerinde hesaplanır; motorlar eşit ağırlıklıdır. Her model ayrı ölçülür, fold skorları seed içinde ortalanır. K-Means merkezlerinin foldlar arası eşleşmesi doğrulanmıştır. Koşullarda motor sayıları ve RUL dağılımları farklı olabileceğinden farklar nedensel etki sayılmaz.

| Model | Koşul | Son gözlem RMSE | Son gözlem MAE |
|---|---|---:|---:|
|lstm_flatten|C1|17.377 ± 0.387|11.738|
|lstm_flatten|C2|14.672 ± 0.254|11.133|
|lstm_flatten|C3|12.135 ± 0.289|8.932|
|lstm_flatten|C4|12.616 ± 0.471|9.540|
|lstm_flatten|C5|11.918 ± 0.291|8.965|
|lstm_flatten|C6|15.456 ± 0.810|12.312|
|lstm_self_attention_flatten|C1|19.682 ± 4.494|14.085|
|lstm_self_attention_flatten|C2|17.590 ± 5.388|13.908|
|lstm_self_attention_flatten|C3|14.763 ± 5.859|11.610|
|lstm_self_attention_flatten|C4|15.610 ± 5.808|12.298|
|lstm_self_attention_flatten|C5|14.430 ± 5.799|11.414|
|lstm_self_attention_flatten|C6|17.086 ± 4.097|13.892|
|lstm_self_attention_pooling|C1|18.538 ± 0.310|12.255|
|lstm_self_attention_pooling|C2|15.554 ± 0.889|11.755|
|lstm_self_attention_pooling|C3|13.630 ± 0.441|10.337|
|lstm_self_attention_pooling|C4|13.337 ± 1.122|9.921|
|lstm_self_attention_pooling|C5|12.250 ± 0.952|9.065|
|lstm_self_attention_pooling|C6|15.069 ± 0.850|11.554|
|lstm_self_attention_last|C1|18.350 ± 0.343|12.044|
|lstm_self_attention_last|C2|14.921 ± 0.761|11.144|
|lstm_self_attention_last|C3|12.361 ± 0.484|9.292|
|lstm_self_attention_last|C4|12.533 ± 0.287|9.393|
|lstm_self_attention_last|C5|11.690 ± 0.586|8.856|
|lstm_self_attention_last|C6|14.573 ± 0.939|11.345|


| Son gözlem koşulu | Motor sayısı (modellerde min–max) |
|---|---:|
|C1|30–30|
|C2|33–33|
|C3|39–39|
|C4|43–43|
|C5|39–39|
|C6|64–64|
