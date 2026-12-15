# FD002 LSTM 16→32→16 karşılaştırması

Dört bağımsız deney: lstm_flatten, lstm_self_attention_flatten, lstm_self_attention_pooling, lstm_self_attention_last.
Mimari ve eğitim referansı: FD001 LSTM 16→32→16 dört deney karşılaştırması. Veri hazırlama referansı: FD002 CNN dört deney altyapısı. Yalnız CNN omurgası üç ayrı tek yönlü LSTM ile değiştirilmiştir. Katmanlar arası ek aktivasyon veya dropout yoktur. Her katman tüm zaman dizisini iletir.

Girdi 40×17; LSTM çıktıları 40×16 → 40×32 → 40×16. Flatten 640 özellik, attention pooling ve son konum 16 özellik üretir. Başlık Dense16 → ReLU → Dropout0.2 → Linear1. Self-attention: 2 head, dropout0, residual+LayerNorm; pooling: öğrenilebilir Linear16→1 skor ve zaman ekseninde softmax. Çıkış ters standardize edilir, kırpılmaz.

Beş seed 101,211,307,1001,2030; motor bazlı dış5/iç3 fold; train/validation/outer stride5; RUL cap125. Koşul bazlı sensor scaler eğitim motorlarının ham satırlarına, motor dengeli hedef ortalama/std eğitim pencerelerine fit edilir. Motor dengeli MSE; ters dönüşüm sonrası motor dengeli RMSE/MAE. AdamW LR0.003/0.0001, weight decay0.001 yalnız matris parametrelerinde; batch256, max100epoch, patience6, min_delta0.05 çevrim, clip1; scheduler yok. Her mimari ayrı LR seçer; üç iç en iyi epoch medyanıyla208 motorda sıfırdan refit yapılır. Dış 52 motor seçimde kullanılmaz. Resmî test kullanılmaz; referans CNN protokolü korunur.

Her deney 150 iç eğitim+25refit; toplam700 eğitim. Epoch checkpoint, optimizer/RNG/shuffle/early-stop state ve tamamlanan iş kontrolü korunmuştur. Önce preflight, sonra run; run doğrulama ve raporu da üretir.

```bash
python -u experiments/fd002/lstm_attention_163216/lstm_flatten/scripts/pipeline.py preflight --out runs/fd002/lstm_attention_163216/lstm_flatten
python -u experiments/fd002/lstm_attention_163216/lstm_flatten/scripts/pipeline.py run --out runs/fd002/lstm_attention_163216/lstm_flatten
```
Diğer üç deney için aynı komutta deney adını değiştirin. Sonuç notebookları eğitim başlatmaz.


## FD002 veri uyarlaması
Sensörler: 2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21. Onaylanmış FD002 seçimindeki 1, 5, 18, 19 çıkarılmıştır. İlk LSTM girdi boyutu 17; hidden 16→32→16 ve diğer model/eğitim ayarları FD001 ile aynıdır. 260 eğitim motoru, dış 208/52 ayrımı; önceki FD002 fold dosyası aynen kullanılır. K-Means 6 koşul ve koşul bazlı z-score her foldun yalnız eğitim motorlarına fit edilir. Zaman sırası ve pencere içinde koşul geçişleri korunur. Koşul bazlı hata, pencerenin son çevrim koşuluyla ve motor dengeli ölçütlerle raporlanır. Resmî test ancak dört deneyin eğitim/doğrulaması tamamlandıktan sonra mevcut checkpointlerle çalıştırılır; yeniden eğitim yapılmaz.

## Tam eğitimden sonra resmî test

Bu komutlar yukarıdaki eğitim dizinini kullanır. Her deneyin `verification.json` dosyası başarılı olmalıdır. Aşağıdaki komutlar mevcut dış-fold checkpointlerini kullanır; yeni eğitim yapmaz:

```bash
for model in lstm_flatten lstm_self_attention_flatten lstm_self_attention_pooling lstm_self_attention_last; do
  python scripts/lstm_attention/official_test.py --dataset fd002 --architecture "$model" --training-dir "runs/fd002/lstm_attention_163216/$model" --out "runs/test/fd002/$model"
done
python scripts/lstm_attention/report_test.py --dataset fd002
```

Test kaynakları `../01_veri_yukleme/data/raw/CMAPSSData/test_FD002.txt` ve aynı klasördeki `RUL_FD002.txt` dosyalarıdır. Dosya SHA256 kayıtları test doğrulama dosyasında bulunur. `official_last` motor başına son gözlem tahminini, `stride5` bütün uygun 40,45,50,... bitişli pencereleri raporlar. Kısa geçmişlerin doldurulma yöntemi test raporunda açıklanmıştır. Her modelin koşul bazlı eğitim/test tabloları, grafikler ve sonuç notebookları kendi sonuç klasöründedir.

Aktif LSTM ayarları her deneyin `config/experiment.json` ve `config/model_shapes.json` dosyalarındadır.

Yerel karşılaştırmalar `runs/local_reports/` altında ayrı klasörlere yazılır. [Üç kümenin genel raporu](../../../README.md#yerel-sonuçları-karşılaştırma) için her kümede yalnızca bir eğitim dizini düzeni kullanın.
