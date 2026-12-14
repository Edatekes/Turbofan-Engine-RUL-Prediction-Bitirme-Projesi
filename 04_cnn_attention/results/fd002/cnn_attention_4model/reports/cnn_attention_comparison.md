# CNN / Self-attention karşılaştırması

Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.
Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.
± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.

| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |
|---|---:|---:|---:|---:|---:|---:|
| cnn_flatten | 15.783 ± 0.286 | 12.341 ± 0.253 | 13.726 | 15.710 | 1.984 | 0.770 |
| cnn_self_attention_flatten | 16.277 ± 0.284 | 12.636 ± 0.280 | 13.138 | 15.997 | 2.859 | 1.641 |
| cnn_self_attention_pooling | 19.985 ± 1.046 | 15.251 ± 0.839 | 15.548 | 20.852 | 5.304 | 1.518 |
| cnn_self_attention_last | 16.261 ± 0.149 | 12.410 ± 0.125 | 13.937 | 16.399 | 2.462 | 0.641 |

## Yorum sınırları
- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.
- Attention modellerinde residual/LayerNorm da eklenir. Pooling ve son-konum modellerinde başlık 640 yerine16girdi alır: kapasite ve toplama yöntemi birlikte değişir.
- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.
- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.
- FD002 üzerinde önceki araştırma kararları vardır; resmî test kullanılmadı. Dış skorla seçilmiş mimari için yeni tarafsız nihai skor iddiası yoktur.
- Negatif tahmin: 773; 125 üstü: 3101. Kırpma yok.

## Kaynaklar
protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.
