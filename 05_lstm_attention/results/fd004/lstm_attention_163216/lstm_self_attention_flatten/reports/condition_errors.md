# FD004 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|lstm_self_attention_flatten|C1|248|1578|17.919 ± 6.060|13.321 ± 4.647|0.196|

|lstm_self_attention_flatten|C2|249|1608|17.277 ± 6.423|12.793 ± 4.802|0.327|

|lstm_self_attention_flatten|C3|247|1520|18.295 ± 5.971|13.296 ± 4.667|-0.114|

|lstm_self_attention_flatten|C4|246|1560|17.400 ± 6.317|12.855 ± 4.746|0.064|

|lstm_self_attention_flatten|C5|249|1641|17.769 ± 6.377|13.157 ± 4.854|-0.179|

|lstm_self_attention_flatten|C6|248|2496|17.431 ± 6.472|12.866 ± 4.763|0.519|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
