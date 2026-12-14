# FD001 — Dört CNN–LSTM deneyi



Dört deney ayrı yürütüldü. Mimari dışında aynı motor ayrımları, aday alanı ve eğitim kuralları kullanıldı. Test skorlarıyla model/ayar seçimi yapılmadı.

## Mimariler

| Deney | Akış |
|---|---|
| Sıralı | Conv16/k5 → ReLU → Conv32/k3 → LSTM → son hidden → Dropout0,3 → Linear1 |
| Paralel | Aynı girdide CNN ve LSTM → bütün zaman çıktılarında kanal concat → adaptive average pooling → Flatten → Dropout0,3 → Linear1 |
| Paralel + FRM | Aynı paralel kollar; concat sonrasında kanal ağırlıklandırma FRM, sonra aynı başlık |
| Paralel + CBAM | CNN kolunun çıkışına kanal32→8→32 ve zaman attention; sonra concat ve aynı başlık |

İkinci convolution sonrasında ReLU yok. CNN zaman boyutu40 korunur. CNNstride1; pencere stride5. LSTM tek katman ve tek yönlü, hidden16/32. BatchNorm veya ek Dense gizli katmanı yok.

## Ortak protokol

FD001;14 sensör; pencere40;cap125;train/validation/outer/teststride5. Sensör ve motor dengeli hedef StandardScaler yalnız ilgili eğitim motorlarına fit. Motor dengeli standardizeMSE; RMSE/MAE ters dönüşümden sonra.

Adagrad LR0,0003/0,001 × wd0,0001/0,00001 × hidden16/32=8aday. Initial accumulator0,1;eps1e-7;lr_decay0;weight decay bütün parametrelere. Clipnorm1. Scheduler yok. Batch256,max100epoch,patience10,min_delta0,03. Beş tohum101,211,307,1001,2030.

Her modelde600iç eğitim+25refit; motorbazlıouter5/inner3. Aday seçimi üç iç en iyi RMSE ortalaması; refit bütçesi seçilen üç en iyi epoch medyanı. Sonrefit ayrıvalidation/earlystop kullanmaz. Resmî testte aynı25model aynen yüklenir; yeni eğitim yok.

## Dış CV ve resmî test sonuçları

| Model | Outer RMSE | Outer MAE | Test stride5 RMSE | Test son pencere RMSE |
|---|---:|---:|---:|---:|
| Sıralı CNN–LSTM | 20.935 ± 0.275 | 16.686 ± 0.312 | 20.630 ± 0.833 | 19.394 ± 0.400 |
| Paralel CNN–LSTM | 24.533 ± 0.138 | 20.111 ± 0.192 | 23.111 ± 0.172 | 24.097 ± 0.124 |
| Paralel + FRM | 25.149 ± 0.146 | 20.793 ± 0.206 | 24.464 ± 0.317 | 24.765 ± 0.125 |
| Paralel + CBAM | 25.659 ± 0.162 | 21.368 ± 0.177 | 25.689 ± 0.263 | 25.392 ± 0.154 |



Outer RMSE: her seed için farklı dış motorların tahminlerini birleştirip motor dengeli hesap. Test: aynı seed içindeki5modelin ayrı test skorlarının ortalaması, ardından5seed özeti. Test ensemble tahmin skoru değildir. ± seed örnekstandart sapması; bağımsız veri tekrarı veya güven aralığı değil.

Testsonpencere: her100motora bir tahmin. Teststride5:40,45,...;kısa geçmişlerde ilk satırı sola tekrarlama. TestaraRUL=sonRUL+songözlemçevrimi-pencerebitişi,cap125. 125üstü/negatif tahminler kırpılmaz.

## Öğrenme tanıları

| Model | İç train RMSE | İç validation RMSE | Gap | En iyi-son validation artışı | 100 epoch’a ulaşan iç eğitim |
|---|---:|---:|---:|---:|---:|
| Sıralı CNN–LSTM | 21.123 | 21.613 | 0.490 | 0.002 | 576/600 |
| Paralel CNN–LSTM | 24.523 | 24.932 | 0.409 | 0.013 | 512/600 |
| Paralel + FRM | 25.295 | 25.770 | 0.475 | 0.003 | 575/600 |
| Paralel + CBAM | 26.579 | 27.047 | 0.468 | 0.000 | 600/600 |



Eğitim ve doğrulama aynı stride5 ile ölçülür. Küçük gap tek başına başarı değildir: yüksek train/validation hatası yetersiz öğrenmeyle de uyumlu olabilir. Bütçeye ulaşmak tek başına daha uzun eğitimin faydalı olacağını kanıtlamaz. Hiçbir ayar gözlenen sonuçlara göre değiştirilmedi.

## Sonuçların yorumu

Bu dört kayıtlı deney içinde sıralı CNN–LSTM hem dış CV hem son-pencere testinde en düşük ortalama RMSE verdi. Bu, test sonucuna göre yeni bir model seçilip tekrar eğitildiği anlamına gelmez; bütün modellerin skorları korunmuştur.

FRM ve CBAM, aynı paralel kontrolün üzerine bu deneyde iyileştirme getirmedi. Bu sonuç modüllerin bütün uygulamaları için genellenemez.

Seçilen iç modellerde eğitim–doğrulama farkı yaklaşık0,4–0,5çevrim olsa da iki hata da yüksek. Özellikle CBAM’in600iç eğitiminin tamamı100epoch sınırına ulaştı; seçilen modellerin eğrileri bütçe sonunda hâlâ azalıyor. Bulgular belirgin aşırı öğrenmeden çok, bu eğitim reçetesi/bütçesi altında yetersiz yakınsamayla uyumludur. Bunun tek nedeninin öğrenme oranı, Adagrad veya mimari olduğu bu deneyle belirlenemez.

Önceki stride1 değerlendirmeleriyle burada kullanılan stride5 skorları doğrudan eşdeğer değildir. Resmî test skorlarının görülmesinden sonra yapılacak ayar değişiklikleri aynı testin bağımsız nihai değerlendirme olma niteliğini sınırlar.

## Dosyalar

Her deneyin results/ klasöründe protokol,600iç/25soncheckpoint,scaler,epochgeçmişleri,seçimtabloları,seedskorları,grafikler ve RESULTS.ipynb bulunur. official_test/ altında modelbaşına tahminler/skorlar ve kullanılan checkpointlerin hashleri vardır.
