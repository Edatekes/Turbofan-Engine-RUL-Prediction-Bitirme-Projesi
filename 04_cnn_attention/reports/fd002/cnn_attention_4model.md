# FD002 — dört CNN okuma yöntemi



Bu deney FD001’deki dört mimariyi FD002’nin 17 sensörü ve eğitim motorlarından öğrenilen condition-wise z-score ile değerlendirir. Resmî test kullanılmadı. Sensör 1, 5, 18 ve 19 çıkarılmıştır. SHAP/LIME nihai test aşamasına bırakıldı.

## Sonuçlar

| Model | Motor dengeli dış RMSE | Dış MAE | İç train | İç validation | Fark |

|---|---:|---:|---:|---:|---:|

| CNN → Flatten | 15.783 ± 0.286 | 12.341 ± 0.253 | 13.726 | 15.710 | 1.984 |

| CNN → Self-attention → Flatten | 16.277 ± 0.284 | 12.636 ± 0.280 | 13.138 | 15.997 | 2.859 |

| CNN → Self-attention → Attention pooling | 19.985 ± 1.046 | 15.251 ± 0.839 | 15.548 | 20.852 | 5.304 |

| CNN → Self-attention → Son zaman konumu | 16.261 ± 0.149 | 12.410 ± 0.125 | 13.937 | 16.399 | 2.462 |

± beş eğitim tohumunun örnek standart sapmasıdır; güven aralığı değildir. Aynı motorlar beş kez bağımsız örnekmiş gibi sayılmaz.

## Sonuçların yorumu

Bu dört model arasında CNN–Flatten en düşük ortalama dış RMSE ve MAE’yi verdi. Attention–Flatten’ın RMSE’si yaklaşık 0,494 çevrim, attention–son konumun RMSE’si 0,478 çevrim daha yüksek. Attention pooling yaklaşık 4,203 çevrim geride kaldı ve tohumlar arasında daha değişkendi. Bu sonuçlar attention’ın genel olarak yararsız olduğunu değil, bu veri ve eğitim düzeninde üstünlük sağlamadığını gösterir.

Seçilen iç checkpoint’lerde eğitim–doğrulama farkı CNN–Flatten için 1,984; attention–Flatten için 2,859; attention pooling için 5,304; son konum için 2,462 çevrimdir. Pooling modelinin hem eğitim hem doğrulama hatası daha yüksek: sorunu yalnız aşırı öğrenmeye bağlamak doğru değildir. Seçilen 75 iç eğitimin tamamı her mimaride erken durdu; erken durdurmanın bulunması tek başına yüksek genelleme başarısı sağlamadı.

Koşul C2 dört modelin hepsinde en düşük ortalama RMSE’yi verdi. C4, pooling dışındaki üç modelde en yüksek hataya sahipti; pooling modelinde en yüksek hata C3’teydi. Her koşulda 256–259 motor temsil ediliyor. Koşul tabloları farklı motor ve pencere ağırlıklarına sahip olduğu için altı RMSE’nin basit ortalaması genel RMSE’ye eşit olmak zorunda değildir.

## Korunan protokol

Pencere uzunluğu 40, RUL tavanı 125; eğitim, iç doğrulama ve dış değerlendirmede pencere adımı 5. Sabit FD002 motor bölmeleri: dış 5-fold ve iç 3-fold. Tohumlar 101, 211, 307, 1001 ve 2030. Her mimarinin 0.003 ve 0.0001 öğrenme oranları iç CV ile ayrı seçilir. Üç en iyi epoch’un medyanıyla 208 motorda sıfırdan yeniden eğitim yapılır; ayrılan 52 motor dış değerlendirmede kullanılır. Tüm dış foldlar birleştirildiğinde her tohum/mimari için 260 motor ve 8.818 pencere bulunur.

CNN kanalları 16→16→16, çekirdekler 5→3→3; causal padding ve konvolüsyon adımı 1. Attention: 16 boyut, 2 başlık, dropout 0; residual bağlantı ve LayerNorm (eps=1e-5). Regresyon başlığı Dense16 → ReLU → Dropout(0.2) → Linear1. Flatten 640, pooling ve son konum 16 özellik üretir. Dolayısıyla parametre sayısı da değişir.

AdamW: betas=(0.9, 0.999), eps=1e-8, yalnız matris parametrelerine weight decay=0.001; gradient clip=1, batch size=256. En fazla 100 epoch, patience=6 ve min_delta=0.05 gerçek çevrim. Scheduler kullanılmaz. Eğitim kaybı motor dengeli MSE’dir. RUL 125 ile sınırlandıktan sonra hedefin ortalama ve standart sapması eğitim pencerelerinde motor dengeli hesaplanır. Tahminler metrikler hesaplanmadan önce gerçek çevrim birimine döndürülür; kırpılmaz.

## FD002 ön işleme ve sızıntı kontrolü

Her iç eğitim ve dış yeniden eğitimde operasyon StandardScaler, K-Means (6 küme, n_init=10, seed=42) ve koşul bazlı sensör ortalama/standart sapmaları yalnız ilgili eğitim motorlarından öğrenilir. Doğrulama veya dış değerlendirme motorlarına fit yapılmaz. Kronolojik sıra korunur; aynı koşuldaki ayrık çevrimler bitiştirilmez. Sensör listesi önceki EDA ve kullanıcı kararıyla belirlenmiştir; sensör seçiminin de tamamen bağımsız nested değerlendirmesi yapıldığı iddia edilmez.

## Aşırı öğrenme yorumu

Eğitim–doğrulama farkı tek başına yeterli değildir. İç metrikler seçilen checkpoint’lere aittir. En iyi epoch’tan son epoch’a doğrulama kötüleşmesi ve erken durma adetleri overfitting_summary.csv dosyasındadır. Son yeniden eğitimde ayrı doğrulama eğrisi bulunmaz. Düşük fark, yüksek eğitim ve doğrulama hatalarıyla birlikte görülüyorsa iyileşme sayılmaz.

## Koşul bazlı hata analizi

Her dış tahmin, hedefin ait olduğu son çevrimin koşuluna atanır; önceki 39 çevrimin aynı koşulda olduğu varsayılmaz. Foldlar arasındaki koşul eşleşmeleri yalnız eğitim küme merkezlerinden doğrulanır. Her koşulda önce motor başına MSE, MAE ve işaretli hata hesaplanır; ardından motorlar eşit ağırlıkla ortalanır. RMSE, motor MSE ortalamasının kareköküdür.

| Model | Koşul | Motor | Pencere | RMSE | MAE | Tahmin − gerçek |

|---|---|---:|---:|---:|---:|---:|

| CNN → Flatten | C1 | 259 | 1342 | 15.651 ± 0.274 | 12.357 | -0.198 |

| CNN → Flatten | C2 | 258 | 1352 | 15.268 ± 0.328 | 11.744 | 0.681 |

| CNN → Flatten | C3 | 256 | 1296 | 15.541 ± 0.341 | 12.071 | 0.208 |

| CNN → Flatten | C4 | 258 | 1322 | 16.349 ± 0.378 | 12.797 | 0.511 |

| CNN → Flatten | C5 | 259 | 1332 | 16.121 ± 0.325 | 12.583 | 0.119 |

| CNN → Flatten | C6 | 259 | 2174 | 15.904 ± 0.268 | 12.528 | 0.272 |

| CNN → Self-attention → Flatten | C1 | 259 | 1342 | 16.303 ± 0.351 | 12.746 | 0.135 |

| CNN → Self-attention → Flatten | C2 | 258 | 1352 | 15.626 ± 0.263 | 11.941 | 0.710 |

| CNN → Self-attention → Flatten | C3 | 256 | 1296 | 16.168 ± 0.355 | 12.466 | 0.410 |

| CNN → Self-attention → Flatten | C4 | 258 | 1322 | 16.905 ± 0.274 | 13.163 | 0.888 |

| CNN → Self-attention → Flatten | C5 | 259 | 1332 | 16.530 ± 0.262 | 12.804 | 0.389 |

| CNN → Self-attention → Flatten | C6 | 259 | 2174 | 16.322 ± 0.244 | 12.716 | 0.557 |

| CNN → Self-attention → Son zaman konumu | C1 | 259 | 1342 | 16.111 ± 0.064 | 12.354 | -0.383 |

| CNN → Self-attention → Son zaman konumu | C2 | 258 | 1352 | 15.687 ± 0.130 | 11.716 | 0.551 |

| CNN → Self-attention → Son zaman konumu | C3 | 256 | 1296 | 16.131 ± 0.192 | 12.282 | -0.241 |

| CNN → Self-attention → Son zaman konumu | C4 | 258 | 1322 | 16.930 ± 0.280 | 12.869 | 0.643 |

| CNN → Self-attention → Son zaman konumu | C5 | 259 | 1332 | 16.594 ± 0.213 | 12.686 | -0.315 |

| CNN → Self-attention → Son zaman konumu | C6 | 259 | 2174 | 16.519 ± 0.256 | 12.635 | -0.049 |

| CNN → Self-attention → Attention pooling | C1 | 259 | 1342 | 20.387 ± 1.245 | 15.626 | -0.813 |

| CNN → Self-attention → Attention pooling | C2 | 258 | 1352 | 19.319 ± 0.863 | 14.536 | -0.157 |

| CNN → Self-attention → Attention pooling | C3 | 256 | 1296 | 20.473 ± 0.981 | 15.466 | -0.577 |

| CNN → Self-attention → Attention pooling | C4 | 258 | 1322 | 19.963 ± 1.103 | 15.161 | 0.175 |

| CNN → Self-attention → Attention pooling | C5 | 259 | 1332 | 20.195 ± 0.893 | 15.461 | -0.503 |

| CNN → Self-attention → Attention pooling | C6 | 259 | 2174 | 19.643 ± 1.103 | 15.154 | -0.750 |

![Koşul hataları](../../results/fd002/cnn_attention_4model/condition_errors.png)

condition_rul_strata.csv dosyası koşul ve RUL aralığına göre sonuçları; transition_seed_scores.csv ise son çevrimde koşul değişimi olan ve olmayan pencereleri gösterir. Yüksek hata yalnız çalışma koşuluna bağlanamaz; RUL dağılımı ve değerlendirilen motorlar da sonucu etkiler.

## Önceki FD002 GRU ile bağlam

Önceki FD002 GRU dış RMSE 15.669 ± 0.090 ve MAE 11.737 ± 0.105 vermişti. Veri ve pencere adımı uyumlu olsa da hedef dönüşümü, mimari, öğrenme oranı araması ve eğitim ayarları farklıdır; bu karşılaştırma tek değişkenli bir ablation değildir. Dış skora göre seçilen modelin skoru bağımsız nihai test başarısı olarak sunulmaz.

## Doğrulama ve yeniden üretim

600 başarılı iç eğitim, 0 sayısal başarısızlık ve 100 refit. Tamamlanan ağırlıkların tamamı yeniden yüklenerek scaler, hedefdönüşümü, aday/epochseçimi ve dıştahminler doğrulandı. 23 hazırlık testi ve 28 checkpoint içeren uçtan uca smoke testi geçti. Bağımsız iç eğitim grupları iki CPU sürecinde çalıştırıldı; model başına 2 thread ve orijinal eğitim fonksiyonu korundu.

Kaynaklar experiments/fd002/cnn_attention_4model; çıktı arşivi results/fd002/cnn_attention_4model. Colab yükleme/Drive hücreleri eklenmedi. FD001, FD003 ve FD004 deneylerine dokunulmadı. Ham veri yeniden kopyalanmadı; ortak doğrulanmış yükleyici kullanılır.

[Yeniden çalıştırma](../../experiments/fd002/cnn_attention_4model/README.md) · [Sonuç notebook’u](../../notebooks/fd002/cnn_attention_4model.ipynb)
