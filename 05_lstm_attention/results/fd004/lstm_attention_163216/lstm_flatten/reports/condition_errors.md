# FD004 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_flatten|C1|248|1578|15.162 ± 0.146|11.095 ± 0.321|0.224|

|lstm_flatten|C2|249|1608|14.388 ± 0.194|10.386 ± 0.344|0.496|

|lstm_flatten|C3|247|1520|15.435 ± 0.194|10.863 ± 0.306|0.227|

|lstm_flatten|C4|246|1560|14.524 ± 0.134|10.585 ± 0.268|0.356|

|lstm_flatten|C5|249|1641|14.710 ± 0.097|10.789 ± 0.261|-0.081|

|lstm_flatten|C6|248|2496|14.336 ± 0.258|10.453 ± 0.408|0.490|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
