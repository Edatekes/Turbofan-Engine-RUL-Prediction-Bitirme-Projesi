# FD002 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_flatten|C1|259|1342|15.106 ± 0.186|11.842 ± 0.242|-0.688|

|lstm_flatten|C2|258|1352|14.569 ± 0.150|11.026 ± 0.272|0.082|

|lstm_flatten|C3|256|1296|14.842 ± 0.114|11.368 ± 0.184|-0.372|

|lstm_flatten|C4|258|1322|15.589 ± 0.132|12.091 ± 0.185|0.133|

|lstm_flatten|C5|259|1332|15.321 ± 0.171|11.736 ± 0.284|-0.364|

|lstm_flatten|C6|259|2174|15.238 ± 0.119|11.756 ± 0.255|-0.379|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
