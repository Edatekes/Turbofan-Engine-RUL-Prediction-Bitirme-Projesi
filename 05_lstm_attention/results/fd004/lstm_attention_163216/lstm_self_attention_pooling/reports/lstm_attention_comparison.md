# LSTM / Self-attention karşılaştırması

Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.
Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.
± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.

| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |
|---|---:|---:|---:|---:|---:|---:|
| lstm_self_attention_pooling | 16.008 ± 0.285 | 11.263 ± 0.301 | 13.598 | 15.927 | 2.329 | 0.626 |

## Yorum sınırları
- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.
- Attention modellerinde residual/LayerNorm da eklenir. Üçüncü modelde başlık 640 yerine16girdi alır: kapasite ve toplama yöntemi birlikte değişir.
- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.
- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.
- FD004 üzerinde önceki araştırma kararları vardır; resmî test kullanılmadı. Dış skorla seçilmiş mimari için yeni tarafsız nihai skor iddiası yoktur.
- Negatif tahmin: 26; 125 üstü: 2674. Kırpma yok.

## Kaynaklar
protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.
