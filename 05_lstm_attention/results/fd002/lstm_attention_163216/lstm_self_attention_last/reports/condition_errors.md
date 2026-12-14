# FD002 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_last|C1|259|1342|14.926 ± 0.159|11.509 ± 0.125|0.447|

|lstm_self_attention_last|C2|258|1352|14.429 ± 0.071|10.645 ± 0.217|1.228|

|lstm_self_attention_last|C3|256|1296|14.705 ± 0.211|11.191 ± 0.272|0.309|

|lstm_self_attention_last|C4|258|1322|15.475 ± 0.212|11.831 ± 0.146|1.012|

|lstm_self_attention_last|C5|259|1332|15.172 ± 0.155|11.541 ± 0.172|0.533|

|lstm_self_attention_last|C6|259|2174|15.239 ± 0.125|11.597 ± 0.178|0.650|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
