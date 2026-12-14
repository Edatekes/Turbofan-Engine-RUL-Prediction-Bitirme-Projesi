# FD001 CNN ve self-attention deneyleri



Dört modelin tamamı FD001 eğitim kümesinin motor bazlı dış5/iç3 değerlendirmesidir. Her tohum100motor/3.386pencere içerir; beştohum101,211,307,1001,2030. Resmîtest kullanılmadı. FD002bu karşılaştırmaya dahil değildir.

İlküçmodel kullanıcı tarafından gönderilen ColabCPU sonuçlarıdır; sonmodel aynı kaynakpaketindeki self-attention+Flatten modelinin yalnız sonkonumokumasına uyarlanmış halidir. Kaynak/model/normalizasyon/eğitim ayrıntıları [yöntem belgesindedir](../../docs/fd001/CNN_ATTENTION_EXPERIMENTS.md).



| Model | Dış RMSE | Dış MAE | İç train | İç validation | İç fark |

|---|---:|---:|---:|---:|---:|

| CNN + Flatten | 14.035 ± 0.433 | 10.993 ± 0.362 | 11.827 | 13.819 | 1.992 |

| CNN + Self-attention + Flatten | 14.894 ± 0.489 | 11.733 ± 0.588 | 11.242 | 14.283 | 3.040 |

| CNN + Self-attention + Attention pooling | 19.303 ± 1.727 | 14.433 ± 1.292 | 14.674 | 19.426 | 4.752 |

| CNN + Self-attention + son zaman konumu | 14.484 ± 0.198 | 10.877 ± 0.159 | 11.850 | 14.731 | 2.881 |



±beştohumun örnekstandartsapmasıdır; güvenaralığı veya bağımsız yeni motor örneklemleri değildir. İçdeğerler seçilen75checkpointin ortalamasıdır; içdoğrulama seçimde kullanılmıştır. Train/validation/outer stride5; heriki içmetrik aynı pencereyoğunluğundadır.



## Sonuçların yorumu

CNN+Flatten en düşük dışRMSEyi ve en düşük içeğitim–doğrulama farkını verdi. Self-attention+Flatten eğitim hatasını düşürürken doğrulama ve dışhatayı artırdı; ekuyum genellemeye dönüşmedi.

Attentionpooling hem yüksek eğitim/doğrulama hatası hem büyük fark ve tohumdeğişkenliği verdi. Daha küçük model olduğu için bu sonuç yalnız aşırı kapasiteye bağlanamaz; okuma biçimi ve bilgiözetleme de değişmiştir.

Sonkonum modeli self-attention+Flattena göre dışRMSEyi0,409azalttı;5tohumun4ünde iyileşti. Fakat içvalidation14,283→14,731yükselirken gap3,040→2,881azaldı; gapazalması tekbaşına overfittingçözümü değildir. DüzCNN+Flatten daha düşükRMSE; sonkonum modeli birazdaha düşükMAE verdi.



| Model | Best-to-last validation artışı | Geç aşırı öğrenme göstergesi | Seçilen iç eğitimlerde erken durma |

|---|---:|---:|---:|

| CNN + Flatten | 0.982 | 54/75 | 73/75 |

| CNN + Self-attention + Flatten | 1.549 | 63/75 | 75/75 |

| CNN + Self-attention + Attention pooling | 1.668 | 66/75 | 75/75 |

| CNN + Self-attention + son zaman konumu | 0.742 | 69/75 | 75/75 |



Gösterge: eniyi doğrulama noktasından son epoch’a eğitimhatası azalırken validationhatasının0,05çevrimden fazla artması. Sıklık ve artış büyüklüğü aynı şey değildir; sonrefit boyunca bağımsız validation eğrisi yoktur.

0,003LR seçimde baskındır: düzCNN23/25, diğerüçmodel25/25. 0,0001bazıkoşularda100epoch sınırına ulaştı. Bu bütçe altında daha düşükLRnin iyi olmaması evrensel optimum LR iddiası değildir.



## Doğrulama ve arşiv

450+150iç eğitim ve75+25refit, toplam700checkpoint. Tüm700checkpoint depodan yeniden yüklendi; sensör/hedefscalerları, motorayrımları, aday/epochseçimleri ve tahminler kontrol edildi. Aktarılan özgün rapor veverificationdosyaları korundu; yeni depo kontrolleri her sonuçdizininin repository_audit/altında.

FarklıCPU/runtime float32yeniden üretimi için tahmin toleransı0,001çevrim, metriktoleransı0,0001çevrim. Dosya hashleri ve veri/grup kimlikleri değiştirilmedi. Bu toleranslar raporlanan özgün skorları değiştirmez.

Dışskorla mimari tercih etmek, o skorun yeni bağımsız test olduğunu göstermez. Önceki FD001EDA/deneyler araştırmageçmişinin parçasıdır. Eski cnn_3katman deneyinden hedefstandardizasyonu,batch,patience,başlık ve değerlendirmeadımı da farklıdır; doğrudan yalnız attention etkisi iddia edilmez.



## Grafikler



### CNN + Flatten — seed101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_flatten_101.png)



### CNN + Self-attention + Flatten — seed101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_self_attention_flatten_101.png)



### CNN + Self-attention + Attention pooling — seed101

![Eğriler](../../results/fd001/cnn_attention_comparison/learning_curves_cnn_self_attention_pooling_101.png)



### CNN + Self-attention + son zaman konumu — seed101

![Eğriler](../../results/fd001/cnn_self_attention_last/learning_curves_cnn_self_attention_last_101.png)
