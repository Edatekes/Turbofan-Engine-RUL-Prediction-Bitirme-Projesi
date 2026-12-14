# FD001: LSTM 16→32→16 ve CNN referansı

Aynı sensörler, motor bölmeleri, beş eğitim tohumu, stride5 ve eğitim protokolü. LSTM omurgası dışında dört eşleşen okuma başlığı korunmuştur. Sonuçlar resmî test değil, dış motor çapraz doğrulama sonuçlarıdır.

| LSTM deney | Motor dengeli RMSE | MAE | İç train RMSE | İç val RMSE | Gap | CNN RMSE |
|---|---:|---:|---:|---:|---:|---:|
| lstm_flatten | 13.211 ± 0.211 | 10.271 ± 0.280 | 12.050 | 13.244 | 1.194 | 14.035 ± 0.433 |
| lstm_self_attention_flatten | 13.515 ± 0.348 | 10.689 ± 0.433 | 12.271 | 13.428 | 1.157 | 14.894 ± 0.489 |
| lstm_self_attention_pooling | 14.267 ± 0.275 | 10.821 ± 0.288 | 12.753 | 14.808 | 2.055 | 19.303 ± 1.727 |
| lstm_self_attention_last | 13.410 ± 0.258 | 10.044 ± 0.225 | 12.034 | 13.331 | 1.297 | 14.484 ± 0.198 |

İlk üç CNN Colab CPU/Python3.13.18, son-konum CNN ve yeni LSTMler yerel CPU/Python3.12.14 ortamında çalıştı. PyTorch2.6.0+cpu ve NumPy2.2.6 aynıdır; donanım ve Python sürümleri birebir aynı değildir.

± beş tohumun örnek standart sapmasıdır; güven aralığı değildir. İç gap, seçilen 75 iç checkpoint’in validation RMSE − train RMSE ortalamasıdır. Dış hata ve öğrenme eğrileriyle birlikte yorumlanmalıdır.

Flatten başlığı 640, pooling/son konum başlığı 16 girdi alır. Bu nedenle fark yalnız attention değil, toplama şekli ve parametre sayısını da içerir. Aynı veri üzerinde tekrarlı araştırma nedeniyle dış skorla seçilen en iyi mimari için bağımsız nihai test iddiası yoktur.

Bu deneyde en düşük dış RMSE sade LSTM+Flatten, en düşük MAE self-attention+son konum modelindedir. Attention eklemek sade LSTMden daha düşük RMSE sağlamadı. Pooling hem dış RMSE hem iç gap açısından diğer üç varyanttan daha zayıf kaldı. Dört LSTM de karşılık gelen CNN referansından daha düşük ortalama dış RMSE verdi; bu farklardan istatistiksel anlamlılık sonucu çıkarılmadı.

Erken durdurma seçilen tüm iç koşularda devreye girdi. İç gap yaklaşık 1.16–2.06 çevrimdir; pozitif gap ve en iyi epoch sonrası kötüleşme devam ettiğinden overfitting tamamen çözüldü denemez.

Her deneyde 150 iç eğitim ve 25 yeniden eğitim tamamlanmış, 175 checkpoint tekrar yüklenmiş; seçim, erken durdurma, scaler ve dış tahminler yeniden hesaplanmıştır. Toplam 700 checkpoint doğrulanmıştır. Resmî test ve önceki deneyler değiştirilmemiştir.
