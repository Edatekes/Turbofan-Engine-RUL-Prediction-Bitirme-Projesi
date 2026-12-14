# FD002 — doğrudan test çıkarımı

Bu aşamada eğitim veya ayar seçimi yapılmadı. Nested CV sırasında kaydedilen her dış-fold refit modeli kendi sensör/hedef scaler kayıtlarıyla kullanıldı.

test_model_scores.csv: her seed/fold modelinin ayrı skoru. test_seed_scores.csv: aynı seed içindeki beş model skorunun aritmetik ortalaması; ensemble tahmin skoru değildir.

test_summary.csv: seed ortalamalarının ortalaması ve örnek standart sapması. Fold modelleri bağımsız tekrarlar gibi yorumlanmaz. Teste göre kazanan seçilmedi.

stride5: 40,45,50,... gözlem sonuna kadar. Geçmişi40tan kısa motorlarda son gözlem, ilk gözlemi sola tekrarlayarak doldurulur.

official_last: her motorun son gözleminden bir tahmin; stride5 ana skorundan ayrı. Ara çevrim hedefi = resmî son RUL + son gözlem çevrimi - pencere bitiş çevrimi; ardından cap125.

Negatif veya125üstü tahminler kırpılmadı. SHAP/LIME bu pakete dahil değil.

              engine_rmse           engine_mae           window_rmse           window_mae          
                     mean       std       mean       std        mean       std       mean       std
scope                                                                                              
official_last   23.315078  0.147186  19.355102  0.120789   23.315078  0.147186  19.355102  0.120789
stride5         26.019248  0.152815  21.681340  0.074953   26.046723  0.148013  21.747806  0.066521
