# FD004 — dört CNN okuma yöntemi



Bu deney FD001’deki dört mimariyi FD004’ün 17 sensörü ve eğitim motorlarından öğrenilen condition-wise z-score ile değerlendirir. Resmî test kullanılmadı. Sensör 1, 5, 18 ve 19 çıkarılmıştır. SHAP/LIME nihai test aşamasına bırakıldı.

## Sonuçlar

| Model | Motor dengeli dış RMSE | Dış MAE | İç train | İç validation | Fark |
|---|---:|---:|---:|---:|---:|
| CNN → Flatten | 15.850 ± 0.162 | 11.807 ± 0.049 | 13.579 | 15.666 | 2.087 |
| CNN → Self-attention → Flatten | 16.033 ± 0.222 | 12.073 ± 0.477 | 13.117 | 15.852 | 2.735 |
| CNN → Self-attention → Attention pooling | 18.223 ± 0.651 | 12.888 ± 0.571 | 13.853 | 18.332 | 4.479 |
| CNN → Self-attention → Son zaman konumu | 15.550 ± 0.062 | 11.178 ± 0.155 | 13.511 | 15.703 | 2.192 |

± beş eğitim tohumunun örnek standart sapmasıdır; güven aralığı değildir. Aynı motorlar beş kez bağımsız örnekmiş gibi sayılmaz.

## Sonuçların yorumu

Self-attention sonrası son zaman konumunu kullanan model, dört aday arasında en düşük ortalama dış RMSE ve MAE’yi verdi. CNN–Flatten’a göre RMSE yaklaşık 0,301, MAE yaklaşık 0,629 çevrim daha düşük. Beş tohumun tamamında CNN–Flatten’dan düşük RMSE elde etti; ancak bu, bağımsız testte üstünlük veya istatistiksel anlamlılık kanıtı değildir.

Son konum modelinin iç eğitim–doğrulama farkı 2,192; sade CNN’in farkı 2,087 çevrimdir. Dolayısıyla dış hata iyileşse de aşırı öğrenmenin çözüldüğünü söylemeyiz. Attention pooling, 18,223 dış RMSE ve 4,479 iç farkla bu gruptaki en zayıf sonucu verdi. Seçilen 75 iç eğitimin tamamı her mimaride erken durdu; erken durdurma tek başına iyi genelleme garantisi değildir.

Son konum modelinde koşul bazlı RMSE, C2’de 14,857 ile en düşük; C1’de 15,986 ile en yüksek. Diğer üç modelde en yüksek hata C3’te. Koşulların RUL dağılımları farklı olabileceği için bunlar nedensel sonuç değildir; ilgili RUL aralığı tabloları da birlikte incelenmelidir.

## Korunan protokol

Pencere uzunluğu 40, RUL tavanı 125; eğitim, iç doğrulama ve dış değerlendirmede pencere adımı 5. Sabit FD004 motor bölmeleri: dış 5-fold ve iç 3-fold. Tohumlar 101, 211, 307, 1001 ve 2030. Her mimarinin 0.003 ve 0.0001 öğrenme oranları iç CV ile ayrı seçilir. Üç en iyi epoch’un medyanıyla ilk dört dış fold için 199, son fold için 200 motorda sıfırdan yeniden eğitim yapılır. Dış değerlendirme grupları sırasıyla 50 ve 49 motordur. Tüm dış foldlar birleştirildiğinde her tohum/mimari için 249 motor ve 10.403 pencere bulunur.

CNN kanalları 16→16→16, çekirdekler 5→3→3; causal padding ve konvolüsyon adımı 1. Attention: 16 boyut, 2 başlık, dropout 0; residual bağlantı ve LayerNorm (eps=1e-5). Regresyon başlığı Dense16 → ReLU → Dropout(0.2) → Linear1. Flatten 640, pooling ve son konum 16 özellik üretir. Dolayısıyla parametre sayısı da değişir.

AdamW: betas=(0.9, 0.999), eps=1e-8, yalnız matris parametrelerine weight decay=0.001; gradient clip=1, batch size=256. En fazla 100 epoch, patience=6 ve min_delta=0.05 gerçek çevrim. Scheduler kullanılmaz. Eğitim kaybı motor dengeli MSE’dir. RUL 125 ile sınırlandıktan sonra hedefin ortalama ve standart sapması eğitim pencerelerinde motor dengeli hesaplanır. Tahminler metrikler hesaplanmadan önce gerçek çevrim birimine döndürülür; kırpılmaz.

## FD004 ön işleme ve sızıntı kontrolü

Her iç eğitim ve dış yeniden eğitimde operasyon StandardScaler, K-Means (6 küme, n_init=10, seed=42) ve koşul bazlı sensör ortalama/standart sapmaları yalnız ilgili eğitim motorlarından öğrenilir. Doğrulama veya dış değerlendirme motorlarına fit yapılmaz. Kronolojik sıra korunur; aynı koşuldaki ayrık çevrimler bitiştirilmez. Sensör listesi önceki EDA ve kullanıcı kararıyla belirlenmiştir; sensör seçiminin de tamamen bağımsız nested değerlendirmesi yapıldığı iddia edilmez.

## Aşırı öğrenme yorumu

Eğitim–doğrulama farkı tek başına yeterli değildir. İç metrikler seçilen checkpoint’lere aittir. En iyi epoch’tan son epoch’a doğrulama kötüleşmesi ve erken durma adetleri overfitting_summary.csv dosyasındadır. Son yeniden eğitimde ayrı doğrulama eğrisi bulunmaz. Düşük fark, yüksek eğitim ve doğrulama hatalarıyla birlikte görülüyorsa iyileşme sayılmaz.

## Koşul bazlı hata analizi

Her dış tahmin, hedefin ait olduğu son çevrimin koşuluna atanır; önceki 39 çevrimin aynı koşulda olduğu varsayılmaz. Foldlar arasındaki koşul eşleşmeleri yalnız eğitim küme merkezlerinden doğrulanır. Her koşulda önce motor başına MSE, MAE ve işaretli hata hesaplanır; ardından motorlar eşit ağırlıkla ortalanır. RMSE, motor MSE ortalamasının kareköküdür.

| Model | Koşul | Motor | Pencere | RMSE | MAE | Tahmin − gerçek |
|---|---|---:|---:|---:|---:|---:|
| CNN → Flatten | C1 | 248 | 1578 | 16.402 ± 0.266 | 12.251 | -0.769 |
| CNN → Flatten | C2 | 249 | 1608 | 15.379 ± 0.309 | 11.424 | -0.539 |
| CNN → Flatten | C3 | 247 | 1520 | 16.432 ± 0.194 | 11.966 | -0.771 |
| CNN → Flatten | C4 | 246 | 1560 | 15.626 ± 0.168 | 11.632 | -0.488 |
| CNN → Flatten | C5 | 249 | 1641 | 15.886 ± 0.213 | 11.811 | -0.811 |
| CNN → Flatten | C6 | 248 | 2496 | 15.453 ± 0.110 | 11.559 | -0.360 |
| CNN → Self-attention → Flatten | C1 | 248 | 1578 | 16.455 ± 0.206 | 12.382 | -0.621 |
| CNN → Self-attention → Flatten | C2 | 249 | 1608 | 15.567 ± 0.352 | 11.716 | -0.314 |
| CNN → Self-attention → Flatten | C3 | 247 | 1520 | 16.526 ± 0.275 | 12.113 | -0.727 |
| CNN → Self-attention → Flatten | C4 | 246 | 1560 | 15.789 ± 0.242 | 11.958 | -0.383 |
| CNN → Self-attention → Flatten | C5 | 249 | 1641 | 16.090 ± 0.329 | 12.177 | -0.790 |
| CNN → Self-attention → Flatten | C6 | 248 | 2496 | 15.739 ± 0.291 | 11.891 | -0.261 |
| CNN → Self-attention → Son zaman konumu | C1 | 248 | 1578 | 15.986 ± 0.078 | 11.612 | -0.062 |
| CNN → Self-attention → Son zaman konumu | C2 | 249 | 1608 | 14.857 ± 0.220 | 10.663 | 0.176 |
| CNN → Self-attention → Son zaman konumu | C3 | 247 | 1520 | 15.727 ± 0.192 | 10.939 | -0.248 |
| CNN → Self-attention → Son zaman konumu | C4 | 246 | 1560 | 15.434 ± 0.151 | 11.107 | 0.097 |
| CNN → Self-attention → Son zaman konumu | C5 | 249 | 1641 | 15.703 ± 0.277 | 11.272 | -0.336 |
| CNN → Self-attention → Son zaman konumu | C6 | 248 | 2496 | 15.260 ± 0.123 | 11.054 | 0.571 |
| CNN → Self-attention → Attention pooling | C1 | 248 | 1578 | 18.130 ± 0.778 | 13.013 | 0.443 |
| CNN → Self-attention → Attention pooling | C2 | 249 | 1608 | 18.052 ± 0.672 | 12.644 | 0.626 |
| CNN → Self-attention → Attention pooling | C3 | 247 | 1520 | 19.195 ± 0.598 | 13.200 | 0.139 |
| CNN → Self-attention → Attention pooling | C4 | 246 | 1560 | 18.088 ± 0.837 | 12.784 | 0.484 |
| CNN → Self-attention → Attention pooling | C5 | 249 | 1641 | 18.121 ± 0.710 | 12.926 | -0.021 |
| CNN → Self-attention → Attention pooling | C6 | 248 | 2496 | 17.922 ± 0.615 | 12.692 | 0.585 |

![Koşul hataları](../../results/fd004/cnn_attention_4model/condition_errors.png)

condition_rul_strata.csv dosyası koşul ve RUL aralığına göre sonuçları; transition_seed_scores.csv ise son çevrimde koşul değişimi olan ve olmayan pencereleri gösterir. Yüksek hata yalnız çalışma koşuluna bağlanamaz; RUL dağılımı ve değerlendirilen motorlar da sonucu etkiler.

## FD002 ile karşılaştırma sınırı

Bu dört mimari, sensör listesi ve eğitim yöntemi FD002 ile aynıdır. Ancak motor sayısı, ömür dağılımı ve bozulma modları değişir. Bu nedenle kümeler arası skor farkı tek bir nedene bağlanamaz. Resmî test kullanılmadı; dış skora göre seçilecek kazanan bağımsız nihai test başarısı olarak sunulmaz.

## Doğrulama ve yeniden üretim

600 başarılı iç eğitim, 0 sayısal başarısızlık ve 100 refit. Tamamlanan ağırlıkların tamamı yeniden yüklenerek scaler, hedefdönüşümü, aday/epochseçimi ve dıştahminler doğrulandı. 23 hazırlık testi ve 28 checkpoint içeren uçtan uca smoke testi geçti. Bağımsız iç eğitim grupları iki CPU sürecinde çalıştırıldı; model başına 2 thread ve orijinal eğitim fonksiyonu korundu.

Kaynaklar experiments/fd004/cnn_attention_4model; çıktı arşivi results/fd004/cnn_attention_4model. Colab yükleme/Drive hücreleri eklenmedi. FD001, FD002 ve FD003 deneylerine dokunulmadı. Ham veri yeniden kopyalanmadı; ortak doğrulanmış yükleyici kullanılır.

[Yeniden çalıştırma](../../experiments/fd004/cnn_attention_4model/README.md) · [Sonuç notebook’u](../../notebooks/fd004/cnn_attention_4model.ipynb)

## FD002 / FD004 sonuç tablosu

SA: self-attention. Veri kümelerinin motorları ve bozulma örüntüleri farklıdır; fark tek bir nedene bağlanamaz.

| Veri | Model | Dış RMSE | Dış MAE |
|---|---|---:|---:|
| FD002 | CNN → Flatten | 15.783 ± 0.286 | 12.341 ± 0.253 |
| FD002 | CNN → Self-attention → Flatten | 16.277 ± 0.284 | 12.636 ± 0.280 |
| FD002 | CNN → Self-attention → Attention pooling | 19.985 ± 1.046 | 15.251 ± 0.839 |
| FD002 | CNN → Self-attention → Son zaman konumu | 16.261 ± 0.149 | 12.410 ± 0.125 |
| FD004 | CNN → Flatten | 15.850 ± 0.162 | 11.807 ± 0.049 |
| FD004 | CNN → Self-attention → Flatten | 16.033 ± 0.222 | 12.073 ± 0.477 |
| FD004 | CNN → Self-attention → Attention pooling | 18.223 ± 0.651 | 12.888 ± 0.571 |
| FD004 | CNN → Self-attention → Son zaman konumu | 15.550 ± 0.062 | 11.178 ± 0.155 |

![Veri kümesi karşılaştırması](../../results/fd004/cnn_attention_4model/fd002_fd004_comparison.png)
