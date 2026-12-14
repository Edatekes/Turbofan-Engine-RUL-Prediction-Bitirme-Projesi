# FD002 — cnn_self_attention_flatten: resmî test

Mevcut 25 dış-fold refit checkpointi doğrudan kullanıldı. Ek eğitim, testte scaler fit veya test sonucuyla ayar seçimi yapılmadı.
Her seed için beş modelin ayrı skorlarının aritmetik ortalaması, sonra beş seed ortalaması ve örnek standart sapması raporlanır. Bu ensemble tahmin skoru değildir; tek final model iddiası yoktur.
official_last: motor başına son gözlemde tek tahmin. stride5: 40,45,50,... bitişleri; son gözlem bu ızgarada değilse yalnız official_last tablosuna girer. 40 çevrimden kısa test motorları official_last için ilk gözlem sola tekrarlanarak doldurulur, stride5 skoruna dahil edilmez.
Ara pencere hedefi = resmî son RUL + gözlem uzunluğu − pencere bitişi; ardından cap125. Son gözlem hedefi resmî RUL dosyasından gelir. Tahminler ters standardize edilir, kırpılmaz. Bütün ölçütler çevrim biriminde motor dengelidir.

| Kapsam | RMSE | MAE |
|---|---:|---:|
|official_last|15.003 ± 0.252|11.587 ± 0.251|
|stride5|16.889 ± 0.591|13.383 ± 0.642|
