# Göreve özgü normalizasyon ile resmî test

Her dış model ilgili görevdeki sensör dönüşümünü ve FD001 hedef dönüşümünü kullanır. Her tohumda beş dış bölme ortalanır. Tablolar beş tohumun ortalamasını ve örnek standart sapmasını verir. Hatalar çevrim cinsindendir.

| Küme | Motor | 40 çevrimden kısa | Beş adımlı pencere |
|---|---:|---:|---:|
| FD001 | 100 | 4 | 1881 |
| FD002 | 259 | 12 | 4895 |
| FD003 | 100 | 1 | 2577 |
| FD004 | 248 | 16 | 6445 |

## Son aşama — official_last

| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
|---|---:|---:|---:|---:|
| CL01_finetuning | 15.021 ± 0.308 | 15.588 ± 0.425 | 14.051 ± 0.328 | 16.269 ± 0.567 |
| CL02_online_ewc | 15.062 ± 0.225 | 15.604 ± 0.449 | 14.092 ± 0.311 | 16.270 ± 0.571 |
| CL03_uniform_replay | 14.249 ± 0.145 | 15.507 ± 0.227 | 13.650 ± 0.449 | 15.546 ± 0.512 |

### MAE

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01_finetuning | 11.034 ± 0.229 | 11.354 ± 0.436 | 10.694 ± 0.260 | 12.455 ± 0.387 |
| CL02_online_ewc | 11.082 ± 0.220 | 11.341 ± 0.459 | 10.714 ± 0.224 | 12.414 ± 0.391 |
| CL03_uniform_replay | 10.179 ± 0.244 | 11.116 ± 0.295 | 10.359 ± 0.247 | 11.815 ± 0.375 |

### Küme bazlı unutma — official_last

| Yöntem | FD001 ΔRMSE | FD002 ΔRMSE | FD003 ΔRMSE | FD004 |
|---|---:|---:|---:|---|
| CL01_finetuning | 1.192 ± 0.503 | 1.003 ± 0.095 | 0.021 ± 0.034 | Uygulanamaz |
| CL02_online_ewc | 1.195 ± 0.423 | 0.987 ± 0.084 | 0.005 ± 0.007 | Uygulanamaz |
| CL03_uniform_replay | 0.685 ± 0.307 | 0.888 ± 0.364 | 0.029 ± 0.024 | Uygulanamaz |

## Son aşama — stride5

| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
|---|---:|---:|---:|---:|
| CL01_finetuning | 15.474 ± 0.363 | 16.662 ± 0.282 | 15.181 ± 0.087 | 16.448 ± 0.196 |
| CL02_online_ewc | 15.459 ± 0.323 | 16.659 ± 0.274 | 15.201 ± 0.144 | 16.442 ± 0.179 |
| CL03_uniform_replay | 14.647 ± 0.257 | 16.551 ± 0.262 | 14.397 ± 0.211 | 15.896 ± 0.264 |

### MAE

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| CL01_finetuning | 12.051 ± 0.495 | 12.900 ± 0.476 | 11.601 ± 0.187 | 12.204 ± 0.204 |
| CL02_online_ewc | 11.997 ± 0.471 | 12.843 ± 0.443 | 11.587 ± 0.191 | 12.156 ± 0.182 |
| CL03_uniform_replay | 11.308 ± 0.412 | 12.682 ± 0.416 | 11.015 ± 0.170 | 11.659 ± 0.209 |

### Küme bazlı unutma — stride5

| Yöntem | FD001 ΔRMSE | FD002 ΔRMSE | FD003 ΔRMSE | FD004 |
|---|---:|---:|---:|---|
| CL01_finetuning | 1.087 ± 0.366 | 0.133 ± 0.134 | 0.319 ± 0.182 | Uygulanamaz |
| CL02_online_ewc | 1.079 ± 0.330 | 0.080 ± 0.092 | 0.299 ± 0.174 | Uygulanamaz |
| CL03_uniform_replay | 0.390 ± 0.248 | 0.057 ± 0.090 | 0.000 ± 0.000 | Uygulanamaz |

## Unutma ve koşul analizi

Unutma, önceki en düşük görev hatasına göre artışın pozitif kısmıdır. Önce her zincir için hesaplanır, ardından bölme ve tohum ortalamaları alınır. Son görev FD004 için sonraki bir ölçüm yoktur.

FD002 ve FD004 için her çevrim kendi koşuluna göre ölçeklenir. Hatalar pencerenin son çevriminin koşuluna göre gruplandırılır. Tüm aşamalar ve BWT [özet tabloda](summary.csv) bulunur.

### FD002: son aşama, son gözlem koşul RMSE

| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| CL01_finetuning | 12.327 | 17.421 | 19.436 | 15.282 | 15.612 | 14.238 |
| CL02_online_ewc | 12.356 | 17.404 | 19.479 | 15.313 | 15.565 | 14.272 |
| CL03_uniform_replay | 11.800 | 17.694 | 19.411 | 15.129 | 14.969 | 14.484 |

### FD004: son aşama, son gözlem koşul RMSE

| Yöntem | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---:|---:|---:|---:|---:|---:|
| CL01_finetuning | 17.536 | 16.549 | 13.320 | 17.630 | 16.100 | 16.233 |
| CL02_online_ewc | 17.564 | 16.606 | 13.341 | 17.580 | 16.094 | 16.223 |
| CL03_uniform_replay | 17.276 | 16.426 | 12.731 | 16.607 | 14.991 | 15.333 |
