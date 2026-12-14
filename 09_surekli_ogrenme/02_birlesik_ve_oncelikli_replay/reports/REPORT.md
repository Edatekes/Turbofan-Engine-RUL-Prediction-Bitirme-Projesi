# Kalan üç sürekli öğrenme deneyi

FD001 → FD002 → FD003 → FD004. Aynı 14 sensör, sabit Task1 scalerları, CNN–Self-attention–Son konum. Task1 checkpointleri yeniden eğitim yapılmadan doğrulanarak kullanıldı.

| Yöntem | Final ortalama RMSE | Average forgetting | BWT | FWT |
|---|---:|---:|---:|---:|
|CL04_ewc_uniform_replay|28.321 ± 0.191|0.306 ± 0.060|-0.142 ± 0.104|-3.421 ± 3.042|
|CL06_residual_priority_replay|28.254 ± 0.155|0.310 ± 0.025|-0.158 ± 0.069|-3.301 ± 2.982|
|CL07_forgetting_priority_replay|28.468 ± 0.321|0.578 ± 0.204|-0.384 ± 0.227|-3.308 ± 2.870|

Her seed için beş dış fold skoru ortalanır; ± beş seedin örnek standart sapmasıdır. 25 fold/seed bağımsız örnek sayılmamıştır. RMSE motor dengeli ve gerçek çevrim birimindedir. Görevler eşit ağırlıklıdır. FWT yalnız görev zinciri tamamlandıktan sonra başlangıç ve önceki görev checkpointlerinden hesaplanmıştır.

## Yorumlama sınırları

Sabit FD001 scalerları çok koşullu görevlerde büyük standartlaştırılmış girdiler üretebilir. Bu, CL yönteminin etkisi ile dağılım değişiminin birlikte değerlendirildiği bir deneydir; koşul bazlı normalizasyon kullanılmamıştır. Eski validation görevleri iç eğitimde checkpoint seçimi için kullanılabildiğinden offline validation-assisted CL olarak raporlanır.

Replay depolaması motor dengelidir. CL04 global uniform örnekleme ve motor ağırlıkları kullanır. CL06/CL07 önce motoru uniform, sonra motor içi pencereyi öncelikle seçer; ikinci motor ağırlığı veya importance correction uygulanmaz. Son kısa batchte replay sayısı current/3 oranına yuvarlanır; loss ağırlıkları 0.75/0.25 kalır. Replay epoch başına daha fazla optimizer adımı yapar. Fisher diagonal empirical, örnek bazlı Gaussian NLL gradyanlarının karelerinden hesaplanır; batch gradyanı karesi değildir.

Resmî test eğitim, scaler, Fisher, buffer veya model seçimine dahil edilmemiştir. Ayrı resmî test raporu yalnız bütün eğitim/doğrulama tamamlandıktan sonra üretilir. Önceki statik araştırmada aynı veri kümelerinin sonuçları görüldüğünden mimari seçimi bağımsız değildir.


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
