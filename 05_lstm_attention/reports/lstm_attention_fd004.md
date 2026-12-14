# FD004 — dört LSTM deneyinin eğitim ve resmî test sonuçları

FD001/FD002 deneylerindeki dört mimari ve eğitim yöntemi FD004 üzerinde ayrı ayrı uygulandı. Üç tek yönlü LSTM katmanının hidden boyutları 16 → 32 → 16; katmanlar arasında dropout yok. Son başlık Dense16 → ReLU → Dropout(0.2) → Linear1. Attention iki başlıklı, residual bağlantılı ve LayerNorm içeriyor.

## Sonuçlar

Bütün RMSE/MAE değerleri ters hedef standardizasyonundan sonra çevrim biriminde motor dengeli hesaplanır. ± işareti beş eğitim tohumunun örnek standart sapmasıdır; güven aralığı değildir.

| Model | Dış CV RMSE | Dış CV MAE | İç eğitim–doğrulama farkı | Resmî son gözlem RMSE | Resmî son gözlem MAE |
|---|---:|---:|---:|---:|---:|
| LSTM → Flatten | 14.756 ± 0.159 | 10.704 ± 0.326 | 1.550 | 14.153 ± 0.181 | 10.547 ± 0.242 |
| LSTM → Self-attention → Flatten | 17.677 ± 6.265 | 13.051 ± 4.739 | 1.442 | 16.564 ± 5.116 | 12.893 ± 4.742 |
| LSTM → Self-attention → Attention pooling | 16.008 ± 0.285 | 11.263 ± 0.301 | 2.329 | 14.727 ± 0.537 | 10.800 ± 0.417 |
| LSTM → Self-attention → Son zaman konumu | 14.772 ± 0.250 | 10.591 ± 0.172 | 1.381 | 14.086 ± 0.537 | 10.350 ± 0.401 |

İç fark, seçilen iç checkpoint’lerde doğrulama RMSE − eğitim RMSE ortalamasıdır. Tek başına overfitting kanıtı veya derecesi olarak kullanılmamalıdır; öğrenme eğrileri ve dış hata birlikte incelenmelidir.

## Dikkat çeken sonuç: iki refit öğrenemedi

Self-attention + Flatten modelinin seed 307 / dış fold 2 ve 3 refitlerinde eğitim RMSE yaklaşık 41.89, dış RMSE yaklaşık 41.91 oldu. Her ikisinde iç seçim LR=0.003 seçmişti; refit süreleri sırasıyla 16 ve 15 epoch. İç doğrulama RMSE değerleri sırasıyla 15.07 ve 14.35 iken yeniden eğitim bu başarıyı koruyamadı.

Fold 2 bütün dış pencerelere yaklaşık 83.185 sabit tahmin verdi; fold 3 tahminleri yaklaşık 82.507 etrafında neredeyse sabit kaldı. Eğitim hatası da yüksek olduğundan bu iki koşunun sorunu yalnız overfitting olarak açıklanamaz: yeniden eğitimde öğrenme/optimizasyon başarısızlığı görülüyor. Kesin mekanizmayı veya yalnız öğrenme oranını neden olarak belirleyen bir kontrollü deney yapılmadı.

Bu iki koşu ana sonuçlardan çıkarılmadı, farklı tohumla tekrar edilmedi ve test sonuçlarına bakarak ayar değiştirilmedi. Bu nedenle Self-attention + Flatten ortalaması ve tohumlar arası değişkenliği belirgin yüksek. Sayısal/checkpoint doğrulamasının geçmesi, her modelin başarıyla öğrendiği anlamına gelmez.

LSTM → Flatten ve attention → son zaman konumu dış CV'de yaklaşık 14.76–14.77 RMSE ile birbirine yakın. Resmî son gözlemde son konum modeli sayısal olarak az daha düşük RMSE verirken Flatten tohumlar arasında daha kararlı. Bu küçük fark tek başına kesin üstünlük kanıtı değildir. Pooling bu deneyde daha yüksek dış hata ve daha büyük iç eğitim–doğrulama farkı verdi.

## Veri ve sızıntı kontrolü

- FD004: 249 eğitim motoru (61.249 satır), 248 resmî test motoru (41.214 satır). Train/test kaynakları ve dosya SHA256 kayıtları ayrıdır.
- Sensörler: 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21. Sensör 1, 5, 18, 19 çıkarılmıştır.
- Önceki FD004 CNN ile aynı motor bazlı dış 5 / iç 3 fold. K-Means ve koşul bazlı z-score her eğitim grubunda yeniden fit edilir; değerlendirme motorlarında fit yapılmaz.
- Pencere 40, RUL tavanı 125, tüm değerlendirmelerde stride 5. Gerçek kronoloji korunur; koşulları aynı olan uzak çevrimler birleştirilmez.
- Tohumlar 101, 211, 307, 1001, 2030. AdamW; LR 0.003 veya 0.0001, batch 256, en fazla 100 epoch, patience 6, min_delta 0.05 çevrim. Scheduler yok.
- Motor dengeli standardize RUL MSE ile eğitim; seçim gerçek çevrim birimindeki motor dengeli RMSE ile yapılır. İç üç fold’un en iyi epoch medyanı dış eğitim motorlarında refit süresidir.

## Resmî test nasıl uygulandı?

Her deneyin eğitim sırasında üretilmiş 25 dış-fold refit checkpoint’i kendi kayıtlı ön işlemcileriyle doğrudan kullanıldı. Test için yeni eğitim yapılmadı. Her model testte ayrı ölçüldü; beş fold modelinin skorları seed içinde ortalandı, ardından beş seed ortalaması/standart sapması hesaplandı. Bu, tahminleri birleştiren ensemble skoru veya bütün eğitim motorlarıyla eğitilmiş tek final model skoru değildir.

`official_last` her motorun yalnız son gözleminde tek tahmin içerir. 40 çevrimden kısa 16 test motorunda ilk normalize gözlem sola tekrarlanarak pencere tamamlanır. `stride5` 40, 45, 50, … bitişlerini içerir; bu 16 kısa motor burada yoktur. Son gözlem stride ızgarasında değilse yalnız `official_last` skoruna girer. Ara pencere hedefi resmî son RUL + son gözlem çevrimi − pencere bitişidir; hedefe cap 125 uygulanır. Tahminlere kırpma uygulanmaz.

Koşul bazlı hata analizinde pencerenin son çevriminin koşulu kullanılır. Pencere içinde başka koşullar bulunabilir. Motor–koşul grupları içinde hatalar hesaplandıktan sonra motorlar eşit ağırlıkla ortalanır; koşullar arasındaki RUL/motor dağılımı farkları nedeniyle sonuçlar nedensel etki olarak yorumlanmaz.

## Doğrulama ve dosyalar

- 600 iç eğitim + 100 dış refit = 700 eğitim; 700 checkpoint tekrar yüklenip doğrulandı. Testte 100 mevcut checkpoint kullanıldı; ek eğitim sayısı 0.
- Eğitim ve seçim fonksiyonlarının FD002 ile eşitliği ve FD004 foldlarının korunması kaynak denetiminde doğrulandı.
- Test tahmin CSV’lerinden genel ve koşul bazlı ölçütler yeniden hesaplandı. Test girdileri ve checkpoint SHA256 kayıtları saklandı.
- [Eğitim raporu](../results/fd004/lstm_attention_163216/REPORT.md)
- [Resmî test raporu ve koşul tabloları](../results/fd004/lstm_attention_163216/OFFICIAL_TEST_REPORT.md)
- [Test notebook](../results/fd004/lstm_attention_163216/OFFICIAL_TEST_RESULTS.ipynb)
- [Kaynak kod ve çalıştırma](../experiments/fd004/lstm_attention_163216/README.md)

SHAP/LIME bu çalıştırmanın kapsamına eklenmedi. Test sonucuna bakarak hiperparametre veya model ağırlığı değiştirilmedi; testten sonra yapılacak yeni ayar seçimleri bu testin bağımsız nihai değerlendirme niteliğini azaltır.
