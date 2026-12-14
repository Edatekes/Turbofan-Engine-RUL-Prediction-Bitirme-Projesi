# CNN attention — FD001, FD002 ve FD004 resmî test değerlendirmesi

Dört CNN mimarisi, eğitildikleri veri kümesinin resmî test dosyalarında değerlendirildi: 12 ayrı deney. Her deneyin 25 mevcut dış-fold refit modeli doğrudan kullanıldı; toplam 300 checkpoint çıkarımı. Yeniden eğitim veya test sonucuyla ayar seçimi yapılmadı.

## Değerlendirme kuralı

Daha önceki dört LSTM deneyinin test kuralı aynen korundu. Pencere 40, cap 125. Sensor/hedef scalerları ve FD002/FD004 K-Means kayıtları her modelin kendi eğitiminden yüklenir; testte fit yapılmaz. Motorların kronolojik sırası korunur.
`official_last`: her motorun son gözleminde bir tahmin. 40 çevrimden kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. `stride5`: 40,45,50,... çevrimlerde biten bütün uygun pencereler; kısa motorları içermez. Ara hedef=resmî son RUL+son gözlem çevrimi−pencere bitiş çevrimi; sonra cap 125. Tahminler ters standardize edilir ve kırpılmaz.
Önce her model için motor dengeli RMSE/MAE hesaplanır. Her seed içinde beş modelin skorları aritmetik ortalanır; tablolar beş seed ortalaması ± örnek standart sapmasıdır. Ensemble tahmin skoru veya tek bir final model skoru değildir. Fold modelleri bağımsız tekrarlar olarak yorumlanmaz.

## Veri ve model eşleştirmesi

| Küme | Eğitim motoru | Resmî test motoru | Sensör | Kısa test geçmişi |
|---|---:|---:|---:|---:|
|FD001|100|100|14|4|
|FD002|260|259|17|12|
|FD004|249|248|17|16|

FD001’de ilk üç model `cnn_attention_comparison`, son konum modeli `cnn_self_attention_last` arşivinden alındı. FD002 ve FD004 kendi `cnn_attention_4model` arşivlerinden alındı. Küme değiştirerek model veya scaler kullanılmadı.

## FD001 sonuçları

| Model | Dış CV RMSE | Son gözlem test RMSE | Son gözlem test MAE | Stride5 test RMSE |
|---|---:|---:|---:|---:|
|CNN → Flatten|14.035 ± 0.433|13.965 ± 0.518|10.566 ± 0.478|14.493 ± 0.595|
|CNN → Self-attention → Flatten|14.894 ± 0.489|14.806 ± 0.266|11.294 ± 0.486|14.868 ± 0.652|
|CNN → Self-attention → Attention pooling|19.303 ± 1.727|18.289 ± 1.599|13.312 ± 1.178|19.465 ± 2.396|
|CNN → Self-attention → Son konum|14.484 ± 0.198|14.018 ± 0.240|10.316 ± 0.193|14.667 ± 0.521|

Bu kümede son gözlem testinde en düşük ortalama RMSE: CNN → Flatten (13.965). Bu yalnız gözlenen sonuç sıralamasıdır; istatistiksel anlamlılık veya her veri kümesinde üstünlük iddiası değildir. Test sonucuyla model ayarları değiştirilmedi.

[Ayrıntılı FD001 test raporu](../results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md)

## FD002 sonuçları

| Model | Dış CV RMSE | Son gözlem test RMSE | Son gözlem test MAE | Stride5 test RMSE |
|---|---:|---:|---:|---:|
|CNN → Flatten|15.783 ± 0.286|14.624 ± 0.107|11.375 ± 0.208|16.482 ± 0.127|
|CNN → Self-attention → Flatten|16.277 ± 0.284|15.003 ± 0.252|11.587 ± 0.251|16.889 ± 0.591|
|CNN → Self-attention → Attention pooling|19.985 ± 1.046|18.024 ± 1.673|13.695 ± 1.479|21.770 ± 1.605|
|CNN → Self-attention → Son konum|16.261 ± 0.149|14.811 ± 0.244|11.015 ± 0.208|17.078 ± 0.165|

Bu kümede son gözlem testinde en düşük ortalama RMSE: CNN → Flatten (14.624). Bu yalnız gözlenen sonuç sıralamasıdır; istatistiksel anlamlılık veya her veri kümesinde üstünlük iddiası değildir. Test sonucuyla model ayarları değiştirilmedi.

| Model | Son gözlemde en yüksek hata koşulu | RMSE |
|---|---|---:|
|CNN → Flatten|C3|16.994|
|CNN → Self-attention → Flatten|C3|17.625|
|CNN → Self-attention → Attention pooling|C3|21.534|
|CNN → Self-attention → Son konum|C3|17.971|

Koşul pencerenin son çevriminden gelir; diğer çevrimlerin aynı koşulda olduğu varsayılmaz. Her motor–koşul eşit motor ağırlığıyla değerlendirilir. Foldlardaki koşul merkezleri doğrulanmıştır. Koşullarda motor sayısı ve RUL dağılımı farklıdır; hata farkı doğrudan koşulun nedensel etkisi değildir.
![FD002 koşul hataları](../results/fd002/cnn_attention_4model/official_test/official_test_condition_errors.png)

[Ayrıntılı FD002 test raporu](../results/fd002/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md)

## FD004 sonuçları

| Model | Dış CV RMSE | Son gözlem test RMSE | Son gözlem test MAE | Stride5 test RMSE |
|---|---:|---:|---:|---:|
|CNN → Flatten|15.850 ± 0.162|15.369 ± 0.420|11.734 ± 0.245|15.188 ± 0.195|
|CNN → Self-attention → Flatten|16.033 ± 0.222|15.549 ± 0.467|11.909 ± 0.578|15.612 ± 0.257|
|CNN → Self-attention → Attention pooling|18.223 ± 0.651|16.064 ± 0.848|11.863 ± 0.664|17.217 ± 0.862|
|CNN → Self-attention → Son konum|15.550 ± 0.062|14.778 ± 0.184|11.076 ± 0.235|14.964 ± 0.084|

Bu kümede son gözlem testinde en düşük ortalama RMSE: CNN → Self-attention → Son konum (14.778). Bu yalnız gözlenen sonuç sıralamasıdır; istatistiksel anlamlılık veya her veri kümesinde üstünlük iddiası değildir. Test sonucuyla model ayarları değiştirilmedi.

| Model | Son gözlemde en yüksek hata koşulu | RMSE |
|---|---|---:|
|CNN → Flatten|C1|17.726|
|CNN → Self-attention → Flatten|C1|17.485|
|CNN → Self-attention → Attention pooling|C1|18.288|
|CNN → Self-attention → Son konum|C1|17.799|

Koşul pencerenin son çevriminden gelir; diğer çevrimlerin aynı koşulda olduğu varsayılmaz. Her motor–koşul eşit motor ağırlığıyla değerlendirilir. Foldlardaki koşul merkezleri doğrulanmıştır. Koşullarda motor sayısı ve RUL dağılımı farklıdır; hata farkı doğrudan koşulun nedensel etkisi değildir.
![FD004 koşul hataları](../results/fd004/cnn_attention_4model/official_test/official_test_condition_errors.png)

[Ayrıntılı FD004 test raporu](../results/fd004/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md)

## Doğrulama ve yeniden üretim

Orijinal eğitim arşivlerinin kaynak kodu/veri/sonuç hashleri kontrol edildi. Seed, fold, aday mimari ve eğitim motorları checkpoint kayıtlarıyla eşleştirildi. Bütün test çıkarımlarında ağırlık hashleri değişmedi. Genel ve koşul bazlı metrikler kaydedilmiş tahmin CSV dosyalarından yeniden hesaplandı (float32 CSV yuvarlaması için 1e-5 çevrim tolerans). Seed ortalamaları tekrar doğrulandı. Pencereleme fonksiyonu LSTM test fonksiyonuyla AST düzeyinde aynıdır; kısa geçmiş/hedefleme ve veri-kümesi eşleştirme testleri geçti.
Dış CV ve son gözlem test tabloları farklı örnek grupları kullanır; aralarındaki fark doğrudan overfitting ölçüsü değildir. Test verisinde eğitim eğrisi veya train–validation gap hesaplanmadı. Eğitim sonuçları korunmuştur. SHAP/LIME uygulanmadı.
[Çalıştırma komutları ve dosya eşleştirmesi](../scripts/cnn_attention/README.md)
