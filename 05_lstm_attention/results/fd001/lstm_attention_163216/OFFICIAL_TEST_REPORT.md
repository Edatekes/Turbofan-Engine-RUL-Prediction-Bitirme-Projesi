# FD001 — Dört LSTM deneyinin resmî test sonuçları



Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.

Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.



| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |

|---|---:|---:|---:|---:|

|lstm_flatten|13.426 ± 0.209|9.968 ± 0.248|14.060 ± 0.461|11.028 ± 0.589|

|lstm_self_attention_flatten|13.711 ± 0.182|10.355 ± 0.320|14.567 ± 0.694|11.562 ± 0.831|

|lstm_self_attention_pooling|13.798 ± 0.420|10.070 ± 0.429|14.731 ± 0.226|11.491 ± 0.341|

|lstm_self_attention_last|12.910 ± 0.156|9.453 ± 0.307|13.496 ± 0.363|10.377 ± 0.268|



Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.



Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.
