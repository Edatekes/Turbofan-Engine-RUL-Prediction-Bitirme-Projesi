# FD002 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_flatten|C1|259|1342|15.179 ± 0.227|11.911 ± 0.241|-1.269|

|lstm_self_attention_flatten|C2|258|1352|14.645 ± 0.190|11.123 ± 0.251|-0.323|

|lstm_self_attention_flatten|C3|256|1296|14.855 ± 0.376|11.451 ± 0.402|-0.935|

|lstm_self_attention_flatten|C4|258|1322|15.679 ± 0.279|12.188 ± 0.322|-0.414|

|lstm_self_attention_flatten|C5|259|1332|15.338 ± 0.299|11.793 ± 0.294|-0.932|

|lstm_self_attention_flatten|C6|259|2174|15.405 ± 0.255|11.915 ± 0.264|-1.018|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
