# FD004 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_last|C1|248|1578|15.162 ± 0.141|10.910 ± 0.242|-0.154|

|lstm_self_attention_last|C2|249|1608|14.276 ± 0.281|10.214 ± 0.193|0.125|

|lstm_self_attention_last|C3|247|1520|15.344 ± 0.339|10.695 ± 0.228|-0.273|

|lstm_self_attention_last|C4|246|1560|14.413 ± 0.313|10.419 ± 0.179|-0.151|

|lstm_self_attention_last|C5|249|1641|14.924 ± 0.430|10.693 ± 0.218|-0.534|

|lstm_self_attention_last|C6|248|2496|14.487 ± 0.178|10.482 ± 0.112|-0.005|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
