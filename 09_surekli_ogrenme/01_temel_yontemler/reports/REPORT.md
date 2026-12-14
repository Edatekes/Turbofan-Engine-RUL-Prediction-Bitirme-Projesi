# İlk üç sürekli öğrenme deneyi

FD001 → FD002 → FD003 → FD004. Aynı 14 sensör, sabit Task1 scalerları, CNN–Self-attention–Son konum. Task1 checkpointleri yeniden eğitim yapılmadan doğrulanarak kullanıldı.

| Yöntem | Final ortalama RMSE | Average forgetting | BWT | FWT |
|---|---:|---:|---:|---:|
|CL01_finetuning|30.887 ± 0.990|2.450 ± 1.083|-2.214 ± 1.146|-5.091 ± 3.256|
|CL02_online_ewc|29.727 ± 0.926|1.730 ± 0.909|-1.577 ± 0.872|-4.033 ± 2.651|
|CL03_uniform_replay|28.242 ± 0.205|0.334 ± 0.065|-0.173 ± 0.107|-3.311 ± 3.030|

Her seed için beş dış fold skoru ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız örnek sayılmamıştır. RMSE motor dengeli ve gerçek çevrim birimindedir. Görevler eşit ağırlıklıdır. FWT yalnız görev zinciri tamamlandıktan sonra başlangıç ve önceki görev checkpointlerinden hesaplanmıştır.

## Yorumlama sınırları

Sabit FD001 scalerları çok koşullu görevlerde büyük standartlaştırılmış girdiler üretebilir. Bu, CL yönteminin etkisi ile dağılım değişiminin birlikte değerlendirildiği bir deneydir; koşul bazlı normalizasyon kullanılmamıştır. Eski validation görevleri iç eğitimde checkpoint seçimi için kullanılabildiğinden offline validation-assisted CL olarak raporlanır.

Replay depolaması motor dengelidir; CL03 buffer genelinde uniform örnekler ve buffer motor sayılarına göre global MSE ağırlıkları uygular. Son kısa batchte replay sayısı current/3 oranına yuvarlanır; loss ağırlıkları 0.75/0.25 kalır. Replay epoch başına daha fazla optimizer adımı yapar. Fisher diagonal empirical, örnek bazlı Gaussian NLL gradyanlarının karelerinden hesaplanır; batch gradyanı karesi değildir.

Resmî test eğitim, scaler, Fisher, buffer veya model seçimine dahil edilmemiştir. Ayrı resmî test raporu yalnız bütün eğitim/doğrulama tamamlandıktan sonra üretilir. Önceki statik araştırmada aynı veri kümelerinin sonuçları görüldüğünden mimari seçimi bağımsız değildir.

## Son görev tamamlandıktan sonra her kümenin hatası

| Yöntem | FD001 RMSE | FD002 RMSE | FD003 RMSE | FD004 RMSE |
|---|---:|---:|---:|---:|
|CL01_finetuning|17.310|43.170|19.656|43.410|
|CL02_online_ewc|15.972|42.651|17.301|42.985|
|CL03_uniform_replay|14.382|41.699|14.884|42.002|

## Sonuçların yorumu

Uniform Replay bu üç yöntem arasında en düşük final ortalama hatayı ve en az unutmayı verdi. EWC, Fine-Tuning’e göre iyileşme sağladı; ancak replay kadar koruma sağlamadı. Bu ifadeler mevcut sabit protokol ve beş tohum için gözlenen sonuçlardır; istatistiksel anlamlılık iddiası değildir.

Bununla birlikte üç yöntem de FD002/FD004’ü iyi öğrenemedi: son aşamada bu kümelerin RMSE değerleri yaklaşık42–43çevrim. Replay’de FD001 ve FD003 yaklaşık14–15çevrim düzeyinde kalırken çok koşullu kümelerin hatası yüksek. **Az unutma, yeni görevlerin başarıyla öğrenildiği anlamına gelmiyor.** Özellikle kötü öğrenilmiş bir görevin sonradan az bozulması, düşük forgetting metriği üretebilir.

Input ölçekleme denetiminde FD001 scalerıyla dönüştürülen FD002/FD004 eğitim girdilerinin en büyük mutlak değerleri yaklaşık6492–6961 standardize birime ulaşıyor; FD003’te bu üst sınır yaklaşık20–22. Bu, sabit FD001 ölçeklemesi altında çok büyük bir giriş dağılımı değişimini gösteriyor. Normalizasyon tercihi burada önemli bir inceleme konusu; ancak tek neden olduğunu kanıtlayan ek kontrollü deney yapılmadı ve sonuçlara bakarak ayarlar değiştirilmedi.

Replay’nin son FD002/FD004 tahminlerinin pencere bazlı standart sapması fold/seed ortalamasında yaklaşık3çevrim. Tahminlerin dar bir aralıkta toplanması, yüksek hatayla birlikte öğrenme yetersizliğine işaret ediyor. Ayrıntılar `final_prediction_spread.csv` içindedir.

## Doğrulama ve kapsam

- 900 yeni görev eğitimi; Task1 için100 mevcut checkpoint doğrulanarak yeniden kullanıldı.
- 300 zincir ve1500 model durumu (eğitilmemiş başlangıç dahil) yüklendi; bütün kaydedilmiş değerlendirme tahminleri yeniden hesaplandı.
- Fold/motor/scaler uyumu, buffer üyelikleri, Fisher birikimi ve epoch seçimi doğrulandı. Altı test geçti; her üç yöntemde optimizer/RNG checkpointinden devam etme sonucu kesintisiz eğitimle birebir karşılaştırıldı.
- Resmî test dosyaları açılmadı. Bu rapor motor bazlı outer CV sonuçlarıdır; ilk üç yöntemin eğitim ve seçim aşamasını kapsar.
- Öğrenme eğrileri güncel eğitim, güncel validation ve görülen-görev ortalama validation değerlerini ayrı gösterir. Son ikisi farklı ölçümlerdir.
- `costs.csv` süre alanı current eğitim ve train-metrik hesabını içerir; validation dahil toplam duvar saati olarak sunulmaz. Fisher süreleri ayrı kaydedilmiştir. `state_memory.csv` kayıtlı tensor/array baytlarını gösterir; process peak RAM ölçümü değildir.
- Replay seçim frekansları bağımsız RNG tohumu ve gerçek batch sayılarından deterministik olarak yeniden oluşturulmuştur; canlı olay günlüğü gibi sunulmaz. Hesap, kaydedilen toplam replay maruziyetiyle doğrulanmıştır.
- Görev sonlarında 2000pencere/80motor üst sınırları korunur. Kısa/geçerli motor sayısı yetersiz olduğunda yalnız mevcut eğitim motorları kullanılır.

## Ek dosyalar

`condition_summary.csv`: FD002/FD004 koşul bazlı sonuçlar; `rul_range_scores.csv`: RUL aralıkları; `chain_metrics.csv` ve `seed_scores.csv`: CL ölçütleri; `fold_seed_means.csv`: fold bazında tohum ortalamaları; `descriptive_fold_seed_quantiles.csv`: betimsel çeyreklikler. Güven aralığı hesabında25fold/tohumun bağımsız olduğu varsayılmamıştır; bu raporda95%güven aralığı verilmemiştir.
