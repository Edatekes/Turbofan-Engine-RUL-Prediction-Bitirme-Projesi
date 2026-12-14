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
official_last   23.209983  0.120511  19.241255  0.066085   23.209983  0.120511  19.241255  0.066085
stride5         25.957032  0.122648  21.583011  0.026304   26.009894  0.126828  21.676296  0.054087
