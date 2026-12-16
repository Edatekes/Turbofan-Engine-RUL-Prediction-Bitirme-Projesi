# FD001 CNN ve self-attention deneyleri

Bu rapor, FD001 eğitim verisindeki dört mimariyi motor bazlı iç içe çapraz doğrulamayla karşılaştırır. Her tohum için beş dış bölmenin toplamında 100 motor ve 3.386 pencere değerlendirilir. Her dış bölmede üç iç bölme kullanılır. Rastgele tohumlar 101, 211, 307, 1001 ve 2030’dur.

Son konum modeli, self-attention çıktısının tamamını düzleştirmek yerine son zaman adımındaki 16 değeri kullanır. [Yöntem belgesi](../../docs/fd001/CNN_ATTENTION_EXPERIMENTS.md) mimarileri, ölçeklemeyi ve eğitim ayarlarını açıklar. [Resmî test sonuçları](../../results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md) ayrı değerlendirilmiştir.

## Çapraz doğrulama sonuçları

| Model | Dış RMSE | Dış MAE | İç eğitim RMSE | İç doğrulama RMSE | İç fark |
|---|---:|---:|---:|---:|---:|
| CNN + Flatten | 14.035 ± 0.433 | 10.993 ± 0.362 | 11.827 | 13.819 | 1.992 |
| CNN + Self-attention + Flatten | 14.894 ± 0.489 | 11.733 ± 0.588 | 11.242 | 14.283 | 3.040 |
| CNN + Self-attention + Attention pooling | 19.303 ± 1.727 | 14.433 ± 1.292 | 14.674 | 19.426 | 4.752 |
| CNN + Self-attention + son zaman konumu | 14.484 ± 0.198 | 10.877 ± 0.159 | 11.850 | 14.731 | 2.881 |

Hatalar çevrim cinsindendir. Dış skorlarda ± işaretinden sonra beş tohum arasındaki örnek standart sapma yer alır. Aynı motorlar kullanıldığı için bu değer bağımsız motor örneklemlerine dayalı bir güven aralığı vermez.

İç skorlar, her mimari için seçilen 75 iç modelin ortalamasıdır. İç fark, doğrulama RMSE’sinden eğitim RMSE’sinin çıkarılmasıyla hesaplanır. İç doğrulama model seçiminde de kullanılır. Eğitim, iç doğrulama ve dış değerlendirmede pencereler beş çevrim arayla alınır.

## Sonuçların yorumu

- **CNN + Flatten** en düşük dış RMSE’yi ve en küçük iç eğitim–doğrulama farkını verdi. Self-attention eklendiğinde eğitim hatası düştü, ancak doğrulama ve dış değerlendirme hataları yükseldi.
- **Attention pooling** en yüksek eğitim ve doğrulama hatalarını, en büyük iç farkı ve dış RMSE’de en yüksek tohumlar arası değişkenliği gösterdi. Bu mimari daha az parametreyle farklı bir zaman özetleme yöntemi kullandığından, sonuç tek başına model kapasitesiyle açıklanamaz.
- **Son zaman konumu** self-attention + Flatten ile karşılaştırıldığında beş tohumun dördünde dış RMSE’yi düşürdü. Ortalama düşüş 0,409 çevrimdi. İç fark 3,040’tan 2,881’e gerilerken doğrulama RMSE’si 14,283’ten 14,731’e yükseldi. Bu nedenle farkın küçülmesi tek başına aşırı öğrenmenin azaldığını göstermez. Son konum modeli dört mimari içinde en düşük dış MAE’yi verdi.

## Erken durdurma ve aşırı öğrenme

| Model | En iyi epoch’tan son epoch’a doğrulama RMSE artışı | Geç aşırı öğrenme göstergesi | Seçilen iç eğitimlerde erken durma |
|---|---:|---:|---:|
| CNN + Flatten | 0.982 | 54/75 | 73/75 |
| CNN + Self-attention + Flatten | 1.549 | 63/75 | 75/75 |
| CNN + Self-attention + Attention pooling | 1.668 | 66/75 | 75/75 |
| CNN + Self-attention + son zaman konumu | 0.742 | 69/75 | 75/75 |

En iyi doğrulama noktasından son epoch’a kadar eğitim hatası azalırken doğrulama hatasının 0,05 çevrimden fazla artması, geç aşırı öğrenme göstergesi olarak sayıldı. Tabloda bu durumun sıklığı ile ortalama artış ayrı gösterilir. Dış eğitim motorlarıyla yapılan son eğitimde (refit) bağımsız doğrulama eğrisi yoktur.

0,003 öğrenme hızı CNN + Flatten için 25 seçimin 23’ünde, diğer üç mimarinin her biri için 25 seçimin tamamında tercih edildi. 0,0001 ile bazı eğitimler 100 epoch sınırına ulaştı. Bu gözlem, denenen adaylar ve eğitim bütçesiyle sınırlıdır.

## Doğrulama ve kapsam

İlk üç mimaride 450 iç eğitim ve 75 refit, son konum modelinde 150 iç eğitim ve 25 refit gerçekleştirildi. Deney doğrulamasında 700 model kaydı yeniden yüklenerek sensör ve hedef ölçekleyicileri, motor ayrımları, aday ve epoch seçimleri ile tahminler kontrol edildi. Depoda [ilk üç mimarinin](../../results/fd001/cnn_attention_comparison/repository_audit/) ve [son konum modelinin](../../results/fd001/cnn_self_attention_last/repository_audit/) doğrulama kayıtları bulunur. Ağırlıklar yerel eğitimle üretilir.

Farklı CPU ortamlarındaki float32 hesapları için mutlak tolerans tahminlerde 0,001 çevrim, metriklerde 0,0001 çevrimdir. Toleranslar yalnızca sayısal doğrulamada kullanılır. Dosya özetleri ve motor kimlikleri tam eşleşmeyle denetlenir. Raporlanan skorlar korunur.

Dış skorlar mimari seçiminde kullanılırsa aynı skorlar bağımsız test performansı olarak yorumlanamaz. FD001 üzerindeki keşifsel analizler ve deney geçmişi de yorumda dikkate alınmalıdır. Hedef standardizasyonu, mini yığın boyutu, erken durdurma sabrı, çıkış katmanları veya değerlendirme adımı farklı olan deneylerle karşılaştırmalarda farkın tamamı attention mekanizmasına bağlanamaz.

## Grafikler

### CNN + Flatten — tohum 101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_flatten_101.png)

### CNN + Self-attention + Flatten — tohum 101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_self_attention_flatten_101.png)

### CNN + Self-attention + Attention pooling — tohum 101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_self_attention_pooling_101.png)

### CNN + Self-attention + son zaman konumu — tohum 101

![Eğriler](../../results/fd001/cnn_self_attention_last/learning_curves_cnn_self_attention_last_101.png)
