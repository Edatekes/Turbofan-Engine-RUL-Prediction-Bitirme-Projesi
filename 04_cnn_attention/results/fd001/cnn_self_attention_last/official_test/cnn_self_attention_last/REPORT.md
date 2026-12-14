# FD001 — cnn_self_attention_last: resmî test

Mevcut 25 dış-fold refit checkpointi doğrudan kullanıldı. Ek eğitim, testte scaler fit veya test sonucuyla ayar seçimi yapılmadı.
Her seed için beş modelin ayrı skorlarının aritmetik ortalaması, sonra beş seed ortalaması ve örnek standart sapması raporlanır. Bu ensemble tahmin skoru değildir; tek final model iddiası yoktur.
official_last: motor başına son gözlemde tek tahmin. stride5: 40,45,50,... bitişleri; son gözlem bu ızgarada değilse yalnız official_last tablosuna girer. 40 çevrimden kısa test motorları official_last için ilk gözlem sola tekrarlanarak doldurulur, stride5 skoruna dahil edilmez.
Ara pencere hedefi = resmî son RUL + gözlem uzunluğu − pencere bitişi; ardından cap125. Son gözlem hedefi resmî RUL dosyasından gelir. Tahminler ters standardize edilir, kırpılmaz. Bütün ölçütler çevrim biriminde motor dengelidir.

| Kapsam | RMSE | MAE |
|---|---:|---:|
|official_last|14.018 ± 0.240|10.316 ± 0.193|
|stride5|14.667 ± 0.521|11.448 ± 0.523|
