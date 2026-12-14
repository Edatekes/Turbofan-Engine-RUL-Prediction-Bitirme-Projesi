# FD001 LSTM 16→32→16 karşılaştırması

Dört bağımsız deney: lstm_flatten, lstm_self_attention_flatten, lstm_self_attention_pooling, lstm_self_attention_last.
Referans: FD001 CNN attention karşılaştırması ve son zaman konumu deneyi. Yalnız CNN omurgası üç ayrı tek yönlü LSTM ile değiştirilmiştir. Katmanlar arası ek aktivasyon veya dropout yoktur. Her katman tüm zaman dizisini iletir.

Girdi 40×14; LSTM çıktıları 40×16 → 40×32 → 40×16. Flatten 640 özellik, attention pooling ve son konum 16 özellik üretir. Başlık Dense16 → ReLU → Dropout0.2 → Linear1. Self-attention: 2 head, dropout0, residual+LayerNorm; pooling: öğrenilebilir Linear16→1 skor ve zaman ekseninde softmax. Çıkış ters standardize edilir, kırpılmaz.

Beş seed 101,211,307,1001,2030; motor bazlı dış5/iç3 fold; train/validation/outer stride5; RUL cap125. Sensor scaler eğitim motorlarının ham satırlarına, motor dengeli hedef ortalama/std eğitim pencerelerine fit edilir. Motor dengeli MSE; ters dönüşüm sonrası motor dengeli RMSE/MAE. AdamW LR0.003/0.0001, weight decay0.001 yalnız matris parametrelerinde; batch256, max100epoch, patience6, min_delta0.05 çevrim, clip1; scheduler yok. Her mimari ayrı LR seçer; üç iç en iyi epoch medyanıyla80motorda sıfırdan refit yapılır. Dış20motor seçimde kullanılmaz. Resmî test kullanılmaz; referans CNN protokolü korunur.

Her deney 150 iç eğitim+25refit; toplam700 eğitim. Epoch checkpoint, optimizer/RNG/shuffle/early-stop state ve tamamlanan iş kontrolü korunmuştur. Önce preflight, sonra run; run doğrulama ve raporu da üretir.

```bash
python -u experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py preflight --out runs/fd001/lstm_attention_163216/lstm_flatten
python -u experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py run --out runs/fd001/lstm_attention_163216/lstm_flatten
```
Diğer üç deney için aynı komutta deney adını değiştirin. Sonuç notebookları eğitim başlatmaz.
