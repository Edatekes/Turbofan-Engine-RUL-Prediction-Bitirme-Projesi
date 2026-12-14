# Sensör normalizasyonunun karşılaştırması

Dördüncü görevden sonra her resmî test motorunun son gözlemi değerlendirilir. Aynı yöntem, dış bölme ve tohumla eşleştirilen 25 zincirin ortalaması verilir. Değişim, göreve özgü ölçekleme sonucundan sabit FD001 sonucunun çıkarılmasıyla hesaplanır. Negatif değişim daha düşük hata demektir. Tüm değerler çevrim cinsindendir.

| Yöntem | Küme | Sabit RMSE | Yeni RMSE | RMSE değişimi | Sabit MAE | Yeni MAE |
|---|---|---:|---:|---:|---:|---:|
| CL01 | FD001 | 15.893 | 15.021 | -0.872 | 12.642 | 11.034 |
| CL01 | FD002 | 45.096 | 15.588 | -29.508 | 38.645 | 11.354 |
| CL01 | FD003 | 19.395 | 14.051 | -5.343 | 15.613 | 10.694 |
| CL01 | FD004 | 44.295 | 16.269 | -28.026 | 38.368 | 12.455 |
| CL02 | FD001 | 15.035 | 15.062 | +0.026 | 11.568 | 11.082 |
| CL02 | FD002 | 44.506 | 15.604 | -28.902 | 38.270 | 11.341 |
| CL02 | FD003 | 17.351 | 14.092 | -3.259 | 13.755 | 10.714 |
| CL02 | FD004 | 43.909 | 16.270 | -27.640 | 38.296 | 12.414 |
| CL03 | FD001 | 14.075 | 14.249 | +0.174 | 10.133 | 10.179 |
| CL03 | FD002 | 43.772 | 15.507 | -28.265 | 37.907 | 11.116 |
| CL03 | FD003 | 14.913 | 13.650 | -1.263 | 10.832 | 10.359 |
| CL03 | FD004 | 43.137 | 15.546 | -27.592 | 37.991 | 11.815 |

## Önceki görevlerde unutma

Her zincirde önceki en iyi RMSE’ye göre artışın pozitif kısmı alınır. FD004 son görev olduğu için sonraki bir aşaması yoktur.

| Yöntem | Küme | Sabit | Göreve özgü | Değişim |
|---|---|---:|---:|---:|
| CL01 | FD001 | 2.003 | 1.192 | -0.811 |
| CL01 | FD002 | 1.205 | 1.003 | -0.202 |
| CL01 | FD003 | 2.927 | 0.021 | -2.906 |
| CL02 | FD001 | 1.173 | 1.195 | +0.023 |
| CL02 | FD002 | 0.991 | 0.987 | -0.004 |
| CL02 | FD003 | 2.913 | 0.005 | -2.907 |
| CL03 | FD001 | 0.383 | 0.685 | +0.301 |
| CL03 | FD002 | 0.696 | 0.888 | +0.192 |
| CL03 | FD003 | 0.246 | 0.029 | -0.217 |

[Eşleşen zincirler](paired_scores.csv) · [Sabit dönüşüm raporu](../../../09_surekli_ogrenme/03_resmi_test/reports/REPORT.md) · [Göreve özgü dönüşüm raporu](REPORT.md)
