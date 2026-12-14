# FD002: LSTM 16→32→16 ve CNN referansı

Aynı sensörler, motor bölmeleri, beş eğitim tohumu, stride5 ve eğitim protokolü. LSTM omurgası dışında dört eşleşen okuma başlığı korunmuştur. Sonuçlar resmî test değil, dış motor çapraz doğrulama sonuçlarıdır.

| LSTM deney | Motor dengeli RMSE | MAE | İç train RMSE | İç val RMSE | Gap | CNN RMSE |
|---|---:|---:|---:|---:|---:|---:|
| lstm_flatten | 15.096 ± 0.116 | 11.633 ± 0.233 | 13.935 | 14.998 | 1.063 | 15.783 ± 0.286 |
| lstm_self_attention_flatten | 15.187 ± 0.262 | 11.743 ± 0.283 | 13.798 | 15.021 | 1.223 | 16.277 ± 0.284 |
| lstm_self_attention_pooling | 16.152 ± 0.427 | 12.272 ± 0.493 | 13.852 | 16.139 | 2.287 | 19.985 ± 1.046 |
| lstm_self_attention_last | 15.001 ± 0.073 | 11.413 ± 0.167 | 13.616 | 14.869 | 1.252 | 16.261 ± 0.149 |

FD002 CNN referansı ve LSTMler aynı veri hazırlama ve motor bölmeleriyle karşılaştırılır. Ortam sürümleri protocol.json dosyalarında kayıtlıdır.

± beş tohumun örnek standart sapmasıdır; güven aralığı değildir. İç gap, seçilen 75 iç checkpoint’in validation RMSE − train RMSE ortalamasıdır. Dış hata ve öğrenme eğrileriyle birlikte yorumlanmalıdır.

Flatten başlığı 640, pooling/son konum başlığı 16 girdi alır. Bu nedenle fark yalnız attention değil, toplama şekli ve parametre sayısını da içerir. Aynı veri üzerinde tekrarlı araştırma nedeniyle dış skorla seçilen en iyi mimari için bağımsız nihai test iddiası yoktur.

Her deneyde 150 iç eğitim ve 25 yeniden eğitim tamamlanmış, 175 checkpoint tekrar yüklenmiş; seçim, erken durdurma, scaler ve dış tahminler yeniden hesaplanmıştır. Toplam 700 checkpoint doğrulanmıştır. Resmî test ve önceki deneyler değiştirilmemiştir.
