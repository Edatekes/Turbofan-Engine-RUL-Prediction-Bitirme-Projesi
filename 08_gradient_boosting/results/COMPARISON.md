# Gradient Boosting küme karşılaştırması

Hatalar çevrim cinsindendir. Dış doğrulama, eğitim motorlarının bir çevrim adımlı dış tahminlerini birleştirir. Resmî test sütunları beş dış modelin ayrı skorlarının ortalamasıdır. ± işareti bu beş skorun örnek standart sapmasını gösterir.

| Küme | Dış RMSE | Dış MAE | Test motoru | Son gözlem RMSE | Son gözlem MAE |
|---|---:|---:|---:|---:|---:|
| [FD001](fd001/official_test/) | 16,378 | 12,972 | 100 | 14,279 ± 0,298 | 10,517 ± 0,276 |
| [FD002](fd002/official_test/) | 17,823 | 13,967 | 259 | 15,556 ± 0,125 | 12,163 ± 0,160 |
| [FD004](fd004/official_test/) | 17,259 | 12,564 | 248 | 17,640 ± 0,222 | 13,181 ± 0,239 |

Aynı resmî motorlar beş modelde de kullanılır. Eğitimde bütün tam pencereler, son gözlem testinde ise motor başına tek pencere değerlendirilir. [Beş çevrim aralıklı test sonuçları dahil bütün skorlar](dataset_comparison.csv).
