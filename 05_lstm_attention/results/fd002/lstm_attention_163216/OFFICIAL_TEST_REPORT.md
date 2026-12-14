# FD002 — Dört LSTM deneyinin resmî test sonuçları



Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.

Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.



| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |

|---|---:|---:|---:|---:|

|lstm_flatten|13.786 ± 0.196|10.527 ± 0.247|15.865 ± 0.169|12.717 ± 0.289|

|lstm_self_attention_flatten|13.894 ± 0.266|10.545 ± 0.285|16.162 ± 0.418|13.012 ± 0.482|

|lstm_self_attention_pooling|14.914 ± 0.419|11.095 ± 0.568|17.308 ± 0.854|13.675 ± 0.933|

|lstm_self_attention_last|13.428 ± 0.099|9.999 ± 0.208|15.339 ± 0.274|11.988 ± 0.370|



Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.



Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.



## Koşul bazlı test hataları

Koşul, tahmin edilen son çevrimin çalışma koşuludur. Her motor–koşulun MSEsi önce kendi pencerelerinde hesaplanır; motorlar eşit ağırlıklıdır. Her model ayrı ölçülür, fold skorları seed içinde ortalanır. K-Means merkezlerinin foldlar arası eşleşmesi doğrulanmıştır. Koşullarda motor sayıları ve RUL dağılımları farklı olabileceğinden farklar nedensel etki sayılmaz.

| Model | Koşul | Son gözlem RMSE | Son gözlem MAE |

|---|---|---:|---:|

|lstm_flatten|C1|11.535 ± 0.212|8.682|

|lstm_flatten|C2|14.594 ± 0.725|11.166|

|lstm_flatten|C3|17.171 ± 0.578|13.366|

|lstm_flatten|C4|11.580 ± 0.426|9.255|

|lstm_flatten|C5|15.350 ± 0.554|11.385|

|lstm_flatten|C6|13.098 ± 0.270|10.273|

|lstm_self_attention_flatten|C1|11.492 ± 0.392|8.691|

|lstm_self_attention_flatten|C2|14.560 ± 0.166|10.952|

|lstm_self_attention_flatten|C3|17.254 ± 0.288|13.538|

|lstm_self_attention_flatten|C4|11.749 ± 0.317|9.403|

|lstm_self_attention_flatten|C5|15.299 ± 0.654|11.362|

|lstm_self_attention_flatten|C6|13.448 ± 0.410|10.296|

|lstm_self_attention_pooling|C1|13.321 ± 0.433|10.109|

|lstm_self_attention_pooling|C2|15.682 ± 0.663|11.923|

|lstm_self_attention_pooling|C3|17.989 ± 0.526|13.585|

|lstm_self_attention_pooling|C4|12.360 ± 0.423|9.544|

|lstm_self_attention_pooling|C5|16.087 ± 0.561|11.508|

|lstm_self_attention_pooling|C6|14.484 ± 0.680|10.785|

|lstm_self_attention_last|C1|11.812 ± 0.242|8.756|

|lstm_self_attention_last|C2|14.221 ± 0.303|10.710|

|lstm_self_attention_last|C3|16.755 ± 0.556|12.750|

|lstm_self_attention_last|C4|10.572 ± 0.416|8.229|

|lstm_self_attention_last|C5|15.202 ± 0.359|11.075|

|lstm_self_attention_last|C6|12.637 ± 0.271|9.576|



| Son gözlem koşulu | Motor sayısı (modellerde min–max) |

|---|---:|

|C1|41–41|

|C2|39–39|

|C3|32–32|

|C4|42–42|

|C5|36–36|

|C6|69–69|
