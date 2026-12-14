# CNN / Self-attention karşılaştırması

Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.
Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.
± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.

| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |
|---|---:|---:|---:|---:|---:|---:|
| cnn_flatten | 15.850 ± 0.162 | 11.807 ± 0.049 | 13.579 | 15.666 | 2.087 | 0.835 |
| cnn_self_attention_flatten | 16.033 ± 0.222 | 12.073 ± 0.477 | 13.117 | 15.852 | 2.735 | 1.390 |
| cnn_self_attention_pooling | 18.223 ± 0.651 | 12.888 ± 0.571 | 13.853 | 18.332 | 4.479 | 0.898 |
| cnn_self_attention_last | 15.550 ± 0.062 | 11.178 ± 0.155 | 13.511 | 15.703 | 2.192 | 0.563 |

## Yorum sınırları
- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.
- Attention modellerinde residual/LayerNorm da eklenir. Pooling ve son-konum modellerinde başlık 640 yerine16girdi alır: kapasite ve toplama yöntemi birlikte değişir.
- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.
- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.
- FD004 üzerinde önceki araştırma kararları vardır; resmî test kullanılmadı. Dış skorla seçilmiş mimari için yeni tarafsız nihai skor iddiası yoktur.
- Negatif tahmin: 832; 125 üstü: 9171. Kırpma yok.

## Kaynaklar
protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.
