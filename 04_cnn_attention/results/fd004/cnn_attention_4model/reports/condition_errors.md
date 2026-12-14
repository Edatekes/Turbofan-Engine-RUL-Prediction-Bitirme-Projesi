# FD004 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|cnn_flatten|C1|248|1578|16.402 ± 0.266|12.251 ± 0.043|-0.769|

|cnn_flatten|C2|249|1608|15.379 ± 0.309|11.424 ± 0.070|-0.539|

|cnn_flatten|C3|247|1520|16.432 ± 0.194|11.966 ± 0.105|-0.771|

|cnn_flatten|C4|246|1560|15.626 ± 0.168|11.632 ± 0.107|-0.488|

|cnn_flatten|C5|249|1641|15.886 ± 0.213|11.811 ± 0.095|-0.811|

|cnn_flatten|C6|248|2496|15.453 ± 0.110|11.559 ± 0.059|-0.360|

|cnn_self_attention_flatten|C1|248|1578|16.455 ± 0.206|12.382 ± 0.382|-0.621|

|cnn_self_attention_flatten|C2|249|1608|15.567 ± 0.352|11.716 ± 0.536|-0.314|

|cnn_self_attention_flatten|C3|247|1520|16.526 ± 0.275|12.113 ± 0.492|-0.727|

|cnn_self_attention_flatten|C4|246|1560|15.789 ± 0.242|11.958 ± 0.501|-0.383|

|cnn_self_attention_flatten|C5|249|1641|16.090 ± 0.329|12.177 ± 0.446|-0.790|

|cnn_self_attention_flatten|C6|248|2496|15.739 ± 0.291|11.891 ± 0.537|-0.261|

|cnn_self_attention_last|C1|248|1578|15.986 ± 0.078|11.612 ± 0.157|-0.062|

|cnn_self_attention_last|C2|249|1608|14.857 ± 0.220|10.663 ± 0.207|0.176|

|cnn_self_attention_last|C3|247|1520|15.727 ± 0.192|10.939 ± 0.221|-0.248|

|cnn_self_attention_last|C4|246|1560|15.434 ± 0.151|11.107 ± 0.147|0.097|

|cnn_self_attention_last|C5|249|1641|15.703 ± 0.277|11.272 ± 0.209|-0.336|

|cnn_self_attention_last|C6|248|2496|15.260 ± 0.123|11.054 ± 0.165|0.571|

|cnn_self_attention_pooling|C1|248|1578|18.130 ± 0.778|13.013 ± 0.654|0.443|

|cnn_self_attention_pooling|C2|249|1608|18.052 ± 0.672|12.644 ± 0.611|0.626|

|cnn_self_attention_pooling|C3|247|1520|19.195 ± 0.598|13.200 ± 0.571|0.139|

|cnn_self_attention_pooling|C4|246|1560|18.088 ± 0.837|12.784 ± 0.595|0.484|

|cnn_self_attention_pooling|C5|249|1641|18.121 ± 0.710|12.926 ± 0.531|-0.021|

|cnn_self_attention_pooling|C6|248|2496|17.922 ± 0.615|12.692 ± 0.575|0.585|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
