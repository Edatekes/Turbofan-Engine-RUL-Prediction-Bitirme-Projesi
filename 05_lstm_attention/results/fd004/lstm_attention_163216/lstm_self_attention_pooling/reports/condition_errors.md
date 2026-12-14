# FD004 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_pooling|C1|248|1578|16.064 ± 0.401|11.439 ± 0.394|0.090|

|lstm_self_attention_pooling|C2|249|1608|15.913 ± 0.215|11.088 ± 0.275|0.300|

|lstm_self_attention_pooling|C3|247|1520|16.718 ± 0.330|11.450 ± 0.379|-0.417|

|lstm_self_attention_pooling|C4|246|1560|15.889 ± 0.323|11.123 ± 0.292|-0.049|

|lstm_self_attention_pooling|C5|249|1641|15.650 ± 0.339|11.167 ± 0.289|-0.385|

|lstm_self_attention_pooling|C6|248|2496|15.799 ± 0.301|11.174 ± 0.301|0.158|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
