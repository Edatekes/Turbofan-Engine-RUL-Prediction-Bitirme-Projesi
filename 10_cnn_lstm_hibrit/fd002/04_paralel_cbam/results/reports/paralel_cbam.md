# FD002 — paralel_cbam Adagrad

Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.
Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.
± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.

| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |
|---|---:|---:|---:|---:|---:|---:|
| paralel_cbam | 24.883 ± 0.107 | 20.337 ± 0.168 | 24.915 | 25.085 | 0.170 | 0.002 |

## Yorum sınırları
- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.
- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.
- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.
- Negatif tahmin: 979; 125 üstü: 77. Kırpma yok.

## Kaynaklar
protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.
