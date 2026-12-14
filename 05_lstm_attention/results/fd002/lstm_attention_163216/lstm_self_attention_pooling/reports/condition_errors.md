# FD002 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_pooling|C1|259|1342|16.431 ± 0.431|12.573 ± 0.486|-0.409|

|lstm_self_attention_pooling|C2|258|1352|15.887 ± 0.445|11.788 ± 0.484|0.099|

|lstm_self_attention_pooling|C3|256|1296|15.873 ± 0.435|12.012 ± 0.466|-0.577|

|lstm_self_attention_pooling|C4|258|1322|16.169 ± 0.481|12.306 ± 0.527|0.162|

|lstm_self_attention_pooling|C5|259|1332|16.389 ± 0.531|12.486 ± 0.626|-0.130|

|lstm_self_attention_pooling|C6|259|2174|16.096 ± 0.339|12.355 ± 0.488|-0.335|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
