# FD002 — iki normalizasyonun kontrollü karşılaştırması

Bu çalışma yalnız FD002 eğitim dosyasını ve önceden eğitilmiş FD001 Task1 checkpoint’lerini kullanır. Resmî test dosyaları okunmadı; FD003/FD004 çalıştırılmadı. Önceki altı CL deneyinin dosyaları değiştirilmedi.

## Tam olarak ne değişti?

| Özellik | Sabit FD001 | FD002 koşul bazlı |
|---|---|---|
| Başlangıç | Aynı eşleşmiş FD001 Task1 ağırlıkları | Aynı ağırlıklar |
| Sensör girdileri | Task1 sensör scaler’ı | İlgili FD002 eğitim motorlarından koşul başına Z-score |
| Hedef | Aynı dondurulmuş Task1 RUL scaler’ı | Aynı scaler |
| K-Means | Yalnız rapor için | Normalizasyon koşulunu belirler |
| Pencereler, motor ayrımları, RNG, optimizer | Aynı | Aynı |

Bu bir FD002 adaptasyon teşhisidir; sıfırdan statik eğitim veya altı yöntemli CL’nin yeniden üretimi değildir. Replay/EWC yoktur. Erken durdurma iki kolda da yalnız FD002 iç doğrulama RMSE’sine bakar. Önceki CL deneyindeki tüm görülmüş görevlerin ortalamasından bu açıdan farklıdır. FD001 unutması ölçülmediğinden sonuç CL sistemini doğrudan değiştirme kararı vermez.

## Sabit ayarlar

14 sensör: [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]. CNN16→16→16 (kernel5,3,3, causal), her Conv sonrası ReLU; self-attention16,2head, residual+LayerNorm; son konum→Dense16→ReLU→Dropout0.2→Linear1. Window40, cap125, bütün pencerelerde stride5. AdamW lr0.0001, matrislerde weight decay0.001, bias/LayerNorm0; betas0.9/0.999, eps1e-8. Batch256, max100, patience6, min_delta0.05 çevrim, clip1, scheduler yok. Motor dengeli standardize MSE; ölçüm ters dönüşüm sonrası motor dengeli RMSE/MAE. Tahmin kırpma yok.

Beş tohum: 101, 211, 307, 1001, 2030; dış 5/iç 3 fold. 150 iç eğitim ve 50 dış refit. Her kolda 3 iç en iyi epoch medyanıyla ilgili dış Task1 checkpoint’inden yeniden FD002 adaptasyonu yapılır. FD001 yeniden eğitilmez. Dış değerlendirme motorları epoch seçmez.

Koşullar: operasyon StandardScaler + KMeans6, n_init20, seed42. Her koşulda sensör StandardScaler. Hepsi yalnız ilgili eğitim motorlarına fit; doğrulama/outer motorlarına yalnız transform. Sıra bozulmaz; aynı koşulda farklı çevrimler birbirine eklenmez. Sensör çıkarma veya değer kırpma yok.

## Dış değerlendirme

| Normalizasyon | RMSE | MAE | Eğitim RMSE | Dış − eğitim farkı |
|---|---:|---:|---:|---:|
| frozen_fd001 | 41.261 ± 0.015 | 36.419 ± 0.027 | 41.163 ± 0.023 | 0.098 ± 0.010 |
| condition_zscore_fd002 | 16.034 ± 0.155 | 12.143 ± 0.134 | 15.049 ± 0.119 | 0.984 ± 0.072 |

Koşul bazlı − sabit FD001 RMSE farkı: **-25.227 ± 0.147 çevrim** (5 tohum). Eşleşmiş 25 dış modelin 25/25’inde koşul bazlı RMSE daha düşük.

Önce 5 fold ortalaması her tohum için hesaplandı; tabloda 5 tohumun ortalaması ± örnek standart sapması var. Bu güven aralığı veya 25 bağımsız test kümesi değildir. Dış değerlendirme eğitim dosyasından ayrılmış motorlardır; resmî test değildir.

## İç doğrulama ve giriş ölçeği

| Normalizasyon | Train RMSE | Validation RMSE | Fark | Ortalama en iyi epoch | En büyük normalize eğitim girdisi |
|---|---:|---:|---:|---:|---:|
| frozen_fd001 | 41.189 | 41.277 | 0.088 | 20.68 | 6961.37 |
| condition_zscore_fd002 | 15.409 | 16.467 | 1.058 | 49.52 | 8.44 |

## Yorum ve sınırlar

Giriş normalizasyonu iki kol arasındaki tek müdahaledir; aynı FD001 ağırlıklarıyla başlanır. Bu nedenle eşleşmiş FD002 doğrulama farkı, bu adaptasyon düzeninde normalizasyon tercihi için doğrudan karşılaştırma sağlar. Bunun FD004’te aynı büyüklükte olacağı veya replay/EWC ile eski bilgilerin korunacağı sonucu çıkarılamaz.

Koşul bazlı işlem hem operasyon kaynaklı ortalama farklarını kaldırır hem koşul içi ölçekleri değiştirir. Bu deney bu iki etkiyi birbirinden ayırmaz. Scaler değişimi, önceden eğitilmiş ağın gördüğü koordinat sistemini de değiştirir; FD001’e geri dönüldüğünde aynı başarı garanti değildir.

RMSE iyileşmesiyle birlikte eğitim–doğrulama farkı da okunmalıdır. Farkın büyümesi tek başına modelin daha kötü olduğunu göstermez; doğrulama hatasının mutlak seviyesi belirleyicidir.

Grafikte epoch başına ortalama eğriler o epoch’a ulaşan koşuları içerir; ilerleyen epoch’lardaki koşu sayısı azalır. Bireysel fold/tohum eğrileri ayrıca verilmiştir. Tüm epoch’lar, motor bazlı dış tahminler, koşul bazlı hata tabloları ve eşleşmiş skorlar reports altında bulunur.

## Bu sonuç ne gösteriyor?

Koşul bazlı normalizasyon dış RMSE’yi yaklaşık **%61.1** düşürdü. İyileşme 25 eşleşmiş değerlendirmenin tamamında görüldü. Bu düzen altında sabit FD001 giriş normalizasyonu, FD002 başarısızlığının önemli bir nedenidir. Tek neden olduğunu veya bütün CL yöntemlerinin aynı miktarda düzeleceğini söylemiyoruz.

Yalnız FD002 eğitim motorlarının motor dengeli ortalama RUL değerini her örneğe sabit tahmin veren kontrol hesabının dış RMSE’si 41.235. Sabit FD001 scaler’lı ağın 41.261 RMSE’si bu basit düzeye çok yakın. Tahminlerin motor dengeli standart sapması sabit scaler’da 2.034, koşul bazlı modelde 36.992 çevrim. Bu bulgular sabit ölçeklemede FD002 ilişkilerinin yeterince öğrenilemediğini destekliyor. Bu hesap yeni bir model eğitimi değildir; yalnız eğitim etiketlerinden hesaplanan sabit ortalamadır.

Sabit scaler’da eğitim ve dış hata arasındaki küçük fark iyi genelleme kanıtı değildir: iki hata da yüksektir. Koşul bazlı modelde fark yaklaşık 1 çevrim olmasına rağmen hem eğitim hem dış hata çok daha düşüktür. Bu nedenle temel sorun bu deneyde aşırı öğrenmeden çok yetersiz öğrenmeyle uyumludur.

Sonraki CL çalışmasında normalizasyonun görevler arasında nasıl korunacağı, replay örneklerinin hangi scaler ile dönüştürüleceği ve FD001 bilgisinin korunup korunmadığı ayrıca sınanmalıdır. Bu çalışma mevcut altı yöntemin yerine geçmez.

## Grafikler

![İç öğrenme eğrileri ve dış RMSE dağılımları](comparison.png)

- [Sabit FD001: bütün fold/tohum öğrenme eğrileri](curves_frozen_fd001.png)
- [Koşul bazlı: bütün fold/tohum öğrenme eğrileri](curves_condition_zscore_fd002.png)

