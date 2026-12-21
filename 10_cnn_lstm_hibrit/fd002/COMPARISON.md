# FD002 hibrit model karşılaştırması

Hatalar çevrim cinsindendir. Resmî son gözlemde 259 motorun her biri için tek tahmin değerlendirilir. Her tohumda beş dış modelin skorları ortalanır. Tabloda beş tohumun ortalaması ve örnek standart sapması gösterilir.

| Mimari | Dış RMSE | Dış MAE | Son gözlem RMSE | Son gözlem MAE |
|---|---:|---:|---:|---:|
| [Sıralı CNN–LSTM](01_sirali/results/official_test/) | 21,124 ± 0,046 | 16,708 ± 0,096 | 19,064 ± 0,152 | 15,237 ± 0,096 |
| [Paralel CNN–LSTM](02_paralel/results/official_test/) | 25,001 ± 0,049 | 20,455 ± 0,033 | 23,210 ± 0,121 | 19,241 ± 0,066 |

[Beş çevrim aralıklı değerlendirme dahil tüm skorlar](comparison.csv).
