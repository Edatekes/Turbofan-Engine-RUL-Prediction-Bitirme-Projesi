# FD004: LSTM 16→32→16 ve CNN referansı

Aynı sensörler, motor bölmeleri, beş eğitim tohumu, stride5 ve eğitim protokolü. LSTM omurgası dışında dört eşleşen okuma başlığı korunmuştur. Sonuçlar resmî test değil, dış motor çapraz doğrulama sonuçlarıdır.

| LSTM deney | Motor dengeli RMSE | MAE | İç train RMSE | İç val RMSE | Gap | CNN RMSE |
|---|---:|---:|---:|---:|---:|---:|
| lstm_flatten | 14.756 ± 0.159 | 10.704 ± 0.326 | 13.303 | 14.853 | 1.550 | 15.850 ± 0.162 |
| lstm_self_attention_flatten | 17.677 ± 6.265 | 13.051 ± 4.739 | 13.333 | 14.776 | 1.442 | 16.033 ± 0.222 |
| lstm_self_attention_pooling | 16.008 ± 0.285 | 11.263 ± 0.301 | 13.598 | 15.927 | 2.329 | 18.223 ± 0.651 |
| lstm_self_attention_last | 14.772 ± 0.250 | 10.591 ± 0.172 | 13.256 | 14.638 | 1.381 | 15.550 ± 0.062 |

FD004 CNN referansı ve LSTMler aynı veri hazırlama ve motor bölmeleriyle karşılaştırılır. Ortam sürümleri protocol.json dosyalarında kayıtlıdır.

± beş tohumun örnek standart sapmasıdır; güven aralığı değildir. İç gap, seçilen 75 iç checkpoint’in validation RMSE − train RMSE ortalamasıdır. Dış hata ve öğrenme eğrileriyle birlikte yorumlanmalıdır.

Flatten başlığı 640, pooling/son konum başlığı 16 girdi alır. Bu nedenle fark yalnız attention değil, toplama şekli ve parametre sayısını da içerir. Aynı veri üzerinde tekrarlı araştırma nedeniyle dış skorla seçilen en iyi mimari için bağımsız nihai test iddiası yoktur.

Her deneyde 150 iç eğitim ve 25 yeniden eğitim tamamlanmış, 175 checkpoint tekrar yüklenmiş; seçim, erken durdurma, scaler ve dış tahminler yeniden hesaplanmıştır. Toplam 700 checkpoint doğrulanmıştır. Resmî test ve önceki deneyler değiştirilmemiştir.
