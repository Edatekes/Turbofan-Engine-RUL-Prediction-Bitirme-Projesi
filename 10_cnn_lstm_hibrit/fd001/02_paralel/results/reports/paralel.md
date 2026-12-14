# FD001 — paralel Adagrad

Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.
Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.
± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.

| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |
|---|---:|---:|---:|---:|---:|---:|
| paralel | 24.533 ± 0.138 | 20.111 ± 0.192 | 24.523 | 24.932 | 0.409 | 0.013 |

## Yorum sınırları
- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.
- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.
- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.
- FD001 üzerinde önceki araştırma kararları vardır; resmî test kullanılmadı. Dış skorla seçilmiş mimari için yeni tarafsız nihai skor iddiası yoktur.
- Negatif tahmin: 554; 125 üstü: 52. Kırpma yok.

## Kaynaklar
protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.
