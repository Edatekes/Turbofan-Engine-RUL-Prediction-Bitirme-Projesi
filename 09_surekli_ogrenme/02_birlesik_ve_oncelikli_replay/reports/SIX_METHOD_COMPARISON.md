# Altı sürekli öğrenme yönteminin karşılaştırması

Altı yöntem aynı motor bölmelerini, 14 sensörü ve FD001 başlangıç ağırlıkları ile ölçekleyicilerini kullanır. Bu rapor outer CV sonuçlarıdır; resmî test kullanılmamıştır.

| Yöntem | Dört görevin final ortalama RMSE | Average Forgetting | BWT |
|---|---:|---:|---:|
|CL01_finetuning|30.887 ± 0.990|2.450 ± 1.083|-2.214 ± 1.146|
|CL02_online_ewc|29.727 ± 0.926|1.730 ± 0.909|-1.577 ± 0.872|
|CL03_uniform_replay|28.242 ± 0.205|0.334 ± 0.065|-0.173 ± 0.107|
|CL04_ewc_uniform_replay|28.321 ± 0.191|0.306 ± 0.060|-0.142 ± 0.104|
|CL06_residual_priority_replay|28.254 ± 0.155|0.310 ± 0.025|-0.158 ± 0.069|
|CL07_forgetting_priority_replay|28.468 ± 0.321|0.578 ± 0.204|-0.384 ± 0.227|

Önce her seed içinde beş dış fold ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız sayılmamıştır.

## Son aşamada her görev

| Yöntem | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
|CL01_finetuning|17.310|43.170|19.656|43.410|
|CL02_online_ewc|15.972|42.651|17.301|42.985|
|CL03_uniform_replay|14.382|41.699|14.884|42.002|
|CL04_ewc_uniform_replay|14.376|41.672|15.231|42.005|
|CL06_residual_priority_replay|14.399|41.624|14.977|42.016|
|CL07_forgetting_priority_replay|14.932|41.441|15.330|42.171|

## Karşılaştırmanın sınırları

CL04 ile CL03 karşılaştırması aynı Uniform Replay yapısına Online EWC eklenmesini inceler. CL06/CL07 motoru eşit, pencereyi motor içinde öncelikli seçer. Bunların CL03 ile farkı hem örnekleme hem öncelik politikasını içerir; yalnız priority etkisi olarak sunulmaz. CL06 ve CL07 arasında ise residual veya sabit referansa göre hata artışı sinyali değişir.

Bütün replay yöntemlerinin depoladığı ham motor/pencere kayıtları eşleşme denetiminden geçmiştir. Priority örneklerin buffer’a alınmasını veya silinmesini belirlemez. Importance correction yoktur (beta0); priority yöntemlerinde replay loss düz örnek MSE ortalamasıdır, motor dengesi sampler ile sağlanır. Güncel veri motor dengeli MSE kullanmaya devam eder.

Sabit FD001 scalerları çok koşullu kümelerde büyük standartlaştırılmış değerler üretir; düşük forgetting yeni görevlerin yeterince öğrenildiğini tek başına göstermez. Görev bazlı hatalar ve öğrenme eğrileri birlikte yorumlanmalıdır. Sonuçlara bakılarak ölçekleme veya hiperparametre değiştirilmedi.

CL04/06/07 için 900 yeni görev eğitimi tamamlandı. 100 Task1 checkpointi yeniden eğitilmeden kullanıldı. EWC/Fisher yalnız CL04’te, öncelik güncellemeleri yalnız CL06/CL07’de uygulanır. Resmî test dosyaları hiçbir aşamada açılmadı.


## Sonuçların kısa yorumu

- **EWC + Uniform Replay:** Final ortalama RMSE28.321; önceki Uniform Replay28.242. Ortalama unutma0.306’ya karşı0.334. Unutmadaki küçük düşüş toplam tahmin hatasına belirgin iyileşme getirmedi; kesin üstünlük iddiası yoktur.
- **Residual Priority:** Final ortalama RMSE28.254, unutma0.310. Uniform Replay’e çok yakın; öncelik hesaplamasının ek maliyeti karşılığında açık bir kazanç görülmedi.
- **Forgetting Priority:** Final ortalama RMSE28.468, unutma0.578. Bu protokolde Uniform Replay’den daha iyi olmadı. Buffer üzerindeki pozitif hata artışını önceliklendirmek, ayrılmış motorlarda daha az unutmayı garanti etmedi.

Üç yeni yöntemde FD002/FD004 son aşama RMSE yaklaşık41–42çevrim; önceki öğrenme güçlüğü devam ediyor. FD001 sabit scalerlarıyla bu görevlerde görülen çok büyük standartlaştırılmış girişler korunmuştur. Bu sorun çözülmeden sadece replay önceliğinin değiştirilmesi genel başarıyı yükseltmedi. Normalizasyonun tek neden olduğunu kanıtlayan bir ablasyon yapılmadı; sonuçlara bakarak ayar değiştirilmedi.

**Bu altı deney içinde mevcut kanıtla sade Uniform Replay en makul başlangıç seçeneği olarak kalıyor:** en düşük final ortalama RMSE'yi vermiş ve priority/Fisher ek hesaplarını gerektirmemiştir. Bu, istatistiksel olarak kesin üstünlük veya genel yöntem sıralaması iddiası değildir. Düşük unutma, yeni görevlerin iyi öğrenildiği anlamına gelmez.

## Tamamlanan doğrulamalar

- 900 yeni görev eğitimi,300 zincir;100 eski Task1 checkpointi yeniden eğitilmeden kullanıldı.
- 1500 model durumu yüklenip bütün değerlendirme tahminleri yeniden hesaplandı.
- 22.936 epochun gerçek replay olasılıkları ve seçim sayıları bağımsız RNG tekrarlarıyla doğrulandı.
- 1200 buffer durumu ilk aşamanın CL03 motor/pencere kayıtlarıyla birebir eşleşti. Priority depolama kararlarını değiştirmedi.
- Forgetting referanslarının eski örneklerde değişmediği, yeni örneklerde ilgili görev sonu seçilmiş checkpointinden hesaplandığı doğrulandı.
- 10 yazılım testi geçti: Fisher, kayıp dengelemesi, örnekleme formülleri, motor dengesi, referansların korunması, üç yöntemde kesintiden devam ve önceki EWC/Uniform Replay hesabıyla sayısal eşleşme dahil.
- **Resmî C-MAPSS test dosyaları kullanılmadı.** Önceki statik ve ilk üç CL deneyinin dosyaları değiştirilmedi.

Süre alanları ve bellek değerlerinin kapsamı README'de belirtilmiştir: tensor/array boyutu process peak RAM değildir; current eğitim+train-metrik süresi toplam duvar saati değildir. Priority süreleri epoch kayıtlarında, Fisher süreleri ayrıca kayıtlıdır. Örnekleme sıklıkları gerçek epoch kayıtlarına dayanır.
