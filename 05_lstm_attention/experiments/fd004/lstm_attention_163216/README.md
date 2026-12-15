# FD004 — dört LSTM attention deneyi

Dört model bağımsız eğitilir: `lstm_flatten`, `lstm_self_attention_flatten`, `lstm_self_attention_pooling`, `lstm_self_attention_last`.

FD001/FD002 ile aynı omurga: tek yönlü üç LSTM, hidden **16 → 32 → 16**, katmanlar arasında dropout yok. Her katman tüm zaman dizisini iletir. Flatten 640 özellik üretir; pooling ve son konum 16 özellik üretir. Başlık Dense16 → ReLU → Dropout0.2 → Linear1. Self-attention 16 özellik / 2 head, dropout0, residual ve LayerNorm; pooling öğrenilebilir Linear16→1 skorları üzerinden zaman softmaxı ve ağırlıklı toplamdır.

## FD004 veri düzeni

249 eğitim motoru; dış foldlarda 199/200 eğitim, 50/49 değerlendirme motoru. Önceki FD004 CNN motor foldları aynen korunur. 248 resmî test motoru, 17 sensör: 2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21. Sensör 1,5,18,19 kullanılmaz.

K-Means (6 koşul) ve koşul bazlı z-score her inner fold ve dış refitte yalnız ilgili eğitim motorlarına fit edilir. Pencereler gerçek motor zaman sırasındadır; aynı koşuldaki çevrimler birleştirilmez. Koşul bazlı hata analizi son çevrim koşuluna göre motor dengeli hesaplanır.

## Değişmeyen eğitim ayarları

- Pencere40, RULcap125; eğitim, doğrulama ve dış değerlendirme stride5.
- Tohumlar101,211,307,1001,2030; motor bazlı dış5/iç3 fold.
- AdamW, LR0.003 veya0.0001; weight decay0.001 yalnız matris parametrelerinde, bias ve LayerNorm affine parametrelerinde0.
- Batch256, max100epoch, patience6, min_delta0.05çevrim, gradient clip1; scheduler yok.
- Motor dengeli eğitim pencereleriyle hedef ortalama/std hesaplanır. Standardize hedef üzerinde motor dengeli MSE; seçim ters dönüşüm sonrası motor dengeli RMSE üzerinden yapılır.
- Üç iç en iyi epoch medyanı ile dış eğitim motorlarında sıfırdan refit. Dış değerlendirme ve test seçimde kullanılmaz. Çıktı kırpılmaz.
- Her mimari150içeğitim+25refit; toplam700eğitim. Kesintiden epoch checkpointiyle devam edilir; tamamlanan kayıtlar hash ile doğrulanıp atlanır.

## Sıra ve komutlar

```bash
python -m pytest experiments/fd004/lstm_attention_163216/tests -q
python -u experiments/fd004/lstm_attention_163216/run_all.py
```

Dört eğitim/doğrulama ve koşul raporu tamamlandıktan sonra mevcut25checkpoint/mimari doğrudan testte kullanılır; yeni eğitim yok:

```bash
for model in lstm_flatten lstm_self_attention_flatten lstm_self_attention_pooling lstm_self_attention_last; do
  python scripts/lstm_attention/official_test.py --dataset fd004 --architecture "$model" --training-dir "runs/fd004/lstm_attention_163216/$model" --out "runs/test/fd004/$model"
done
python scripts/lstm_attention/report_test.py --dataset fd004
```

`official_last`: motor başına son gözlem tahmini; kısa geçmişler ilk gözlem sola tekrarlanarak40a doldurulur. `stride5`:40,45,50,... bitişli pencereler;40tan kısa motorlar bu skorda bulunmaz. Resmî son RUL dosyası kullanılır; ara hedef=son RUL+gözlem uzunluğu−pencere bitişi, ardından cap125. Kayıtlı scalerlarla ters standardizasyon yapılır.

Her seedde beş modelin ayrı skorları ortalanır; sonra beş seed ortalaması/örnek standart sapması verilir. Ensemble tahmin skoru değildir. Yerel testler `runs/test/fd004/<mimari>/` altında saklanır.

Yerel karşılaştırmalar `runs/local_reports/` altında ayrı klasörlere yazılır. [Üç kümenin genel raporu](../../../README.md#yerel-sonuçları-karşılaştırma) için her kümede yalnızca bir eğitim dizini düzeni kullanın.
