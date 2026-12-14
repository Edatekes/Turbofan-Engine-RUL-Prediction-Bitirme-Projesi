# Göreve özgü normalizasyon ile dış doğrulama

FD001 → FD002 → FD003 → FD004. Aynı 14 sensör, göreve özgü sensör ölçekleme, sabit FD001 hedef dönüşümü, CNN–Self-attention–Son konum. Task1 checkpointleri yeniden eğitim yapılmadan doğrulanarak kullanıldı.

| Yöntem | Final ortalama RMSE | Average forgetting | BWT | FWT |
|---|---:|---:|---:|---:|
|CL01_finetuning|16.465 ± 0.185|1.570 ± 0.150|-1.279 ± 0.095|22.241 ± 1.121|
|CL02_online_ewc|16.469 ± 0.200|1.549 ± 0.173|-1.255 ± 0.130|22.186 ± 1.179|
|CL03_uniform_replay|15.630 ± 0.116|0.827 ± 0.179|-0.356 ± 0.184|22.713 ± 1.088|

Her seed için beş dış fold skoru ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız örnek sayılmamıştır. RMSE motor dengeli ve gerçek çevrim birimindedir. Görevler eşit ağırlıklıdır. FWT yalnız görev zinciri tamamlandıktan sonra başlangıç ve önceki görev checkpointlerinden hesaplanmıştır.

## Yorumlama sınırları

FD002 ve FD004 için altı koşul, FD003 için tek bir sensör dönüşümü kullanılır. FWT hesabında sonraki görevin eğitim motorlarından elde edilen dönüşüm kullanılır. Dolayısıyla FWT görev verisine hiç erişmeden yapılan aktarımı ölçmez. Eski validation görevleri iç eğitimde checkpoint seçimi için kullanılabildiğinden offline validation-assisted CL olarak raporlanır.

Replay depolaması motor dengelidir; CL03 buffer genelinde uniform örnekler ve buffer motor sayılarına göre global MSE ağırlıkları uygular. Son kısa batchte replay sayısı current/3 oranına yuvarlanır; loss ağırlıkları 0.75/0.25 kalır. Replay epoch başına daha fazla optimizer adımı yapar. Fisher diagonal empirical, örnek bazlı Gaussian NLL gradyanlarının karelerinden hesaplanır; batch gradyanı karesi değildir.

Resmî test eğitim, scaler, Fisher, buffer veya model seçimine dahil edilmemiştir. Ayrı resmî test raporu yalnız bütün eğitim/doğrulama tamamlandıktan sonra üretilir. Önceki statik araştırmada aynı veri kümelerinin sonuçları görüldüğünden mimari seçimi bağımsız değildir.
