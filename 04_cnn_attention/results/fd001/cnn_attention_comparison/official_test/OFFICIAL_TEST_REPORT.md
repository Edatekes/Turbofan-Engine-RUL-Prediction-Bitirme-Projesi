# FD001 — Dört CNN deneyinin resmî test sonuçları

Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.
Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.

| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |
|---|---:|---:|---:|---:|
|cnn_flatten|13.965 ± 0.518|10.566 ± 0.478|14.493 ± 0.595|11.427 ± 0.575|
|cnn_self_attention_flatten|14.806 ± 0.266|11.294 ± 0.486|14.868 ± 0.652|11.685 ± 0.667|
|cnn_self_attention_pooling|18.289 ± 1.599|13.312 ± 1.178|19.465 ± 2.396|14.894 ± 2.040|
|cnn_self_attention_last|14.018 ± 0.240|10.316 ± 0.193|14.667 ± 0.521|11.448 ± 0.523|

Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.

Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.
