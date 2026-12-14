# FD002 — koşul bazlı dış hata analizi



Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.

Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.

Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.

| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |

|---|---|---:|---:|---:|---:|---:|

|cnn_flatten|C1|259|1342|15.651 ± 0.274|12.357 ± 0.265|-0.198|

|cnn_flatten|C2|258|1352|15.268 ± 0.328|11.744 ± 0.292|0.681|

|cnn_flatten|C3|256|1296|15.541 ± 0.341|12.071 ± 0.267|0.208|

|cnn_flatten|C4|258|1322|16.349 ± 0.378|12.797 ± 0.287|0.511|

|cnn_flatten|C5|259|1332|16.121 ± 0.325|12.583 ± 0.282|0.119|

|cnn_flatten|C6|259|2174|15.904 ± 0.268|12.528 ± 0.222|0.272|

|cnn_self_attention_flatten|C1|259|1342|16.303 ± 0.351|12.746 ± 0.303|0.135|

|cnn_self_attention_flatten|C2|258|1352|15.626 ± 0.263|11.941 ± 0.299|0.710|

|cnn_self_attention_flatten|C3|256|1296|16.168 ± 0.355|12.466 ± 0.302|0.410|

|cnn_self_attention_flatten|C4|258|1322|16.905 ± 0.274|13.163 ± 0.285|0.888|

|cnn_self_attention_flatten|C5|259|1332|16.530 ± 0.262|12.804 ± 0.284|0.389|

|cnn_self_attention_flatten|C6|259|2174|16.322 ± 0.244|12.716 ± 0.217|0.557|

|cnn_self_attention_last|C1|259|1342|16.111 ± 0.064|12.354 ± 0.106|-0.383|

|cnn_self_attention_last|C2|258|1352|15.687 ± 0.130|11.716 ± 0.157|0.551|

|cnn_self_attention_last|C3|256|1296|16.131 ± 0.192|12.282 ± 0.084|-0.241|

|cnn_self_attention_last|C4|258|1322|16.930 ± 0.280|12.869 ± 0.188|0.643|

|cnn_self_attention_last|C5|259|1332|16.594 ± 0.213|12.686 ± 0.163|-0.315|

|cnn_self_attention_last|C6|259|2174|16.519 ± 0.256|12.635 ± 0.203|-0.049|

|cnn_self_attention_pooling|C1|259|1342|20.387 ± 1.245|15.626 ± 1.041|-0.813|

|cnn_self_attention_pooling|C2|258|1352|19.319 ± 0.863|14.536 ± 0.763|-0.157|

|cnn_self_attention_pooling|C3|256|1296|20.473 ± 0.981|15.466 ± 0.798|-0.577|

|cnn_self_attention_pooling|C4|258|1322|19.963 ± 1.103|15.161 ± 0.821|0.175|

|cnn_self_attention_pooling|C5|259|1332|20.195 ± 0.893|15.461 ± 0.793|-0.503|

|cnn_self_attention_pooling|C6|259|2174|19.643 ± 1.103|15.154 ± 0.843|-0.750|



Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.

![Koşul hataları](../condition_errors.png)
