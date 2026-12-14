# SVR küme karşılaştırması

Hatalar çevrim cinsindendir. Dış doğrulama, eğitim motorlarının bir çevrim adımlı dış tahminlerini birleştirir. Resmî test sütunları beş dış modelin ayrı skorlarının ortalamasıdır. ± işareti bu beş skorun örnek standart sapmasını gösterir.

| Küme | Dış RMSE | Dış MAE | Test motoru | Son gözlem RMSE | Son gözlem MAE |
|---|---:|---:|---:|---:|---:|
| [FD001](fd001/official_test/) | 13,155 | 10,004 | 100 | 13,426 ± 0,415 | 9,993 ± 0,210 |
| [FD002](fd002/official_test/) | 15,309 | 11,673 | 259 | 14,205 ± 0,721 | 10,484 ± 0,564 |
| [FD004](fd004/official_test/) | 14,669 | 10,280 | 248 | 13,796 ± 0,077 | 10,263 ± 0,189 |

Aynı resmî motorlar beş modelde de kullanılır. Eğitimde bütün tam pencereler, son gözlem testinde ise motor başına tek pencere değerlendirilir. [Beş çevrim aralıklı test sonuçları dahil bütün skorlar](dataset_comparison.csv).
