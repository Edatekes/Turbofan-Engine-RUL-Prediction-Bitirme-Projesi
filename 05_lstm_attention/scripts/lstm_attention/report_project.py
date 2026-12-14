from pathlib import Path
import json
import pandas as pd
r=Path(__file__).resolve().parents[2];archs=['lstm_flatten','lstm_self_attention_flatten','lstm_self_attention_pooling','lstm_self_attention_last'];names=['LSTM + Flatten','LSTM + Self-attention + Flatten','LSTM + Self-attention + Attention pooling','LSTM + Self-attention + Son konum']
lines=['# FD001 ve FD002: dört LSTM deneyinin eğitim ve resmî test değerlendirmesi','',
'Her kümede modeller ayrı eğitildi. FD001 checkpointleri FD002 üzerinde kullanılmadı. Omurga üç tek yönlü LSTM katmanıdır: hidden 16 → 32 → 16. Aynı dört okuma başlığı ve aynı eğitim protokolü korundu.','',
'## Ortak deney düzeni','',
'Pencere 40, RUL tavanı 125, eğitim/doğrulama stride5; beş tohum 101, 211, 307, 1001, 2030. Motor bazlı dış 5-fold / iç 3-fold. AdamW; LR 0.003 veya 0.0001, weight decay 0.001 yalnız matris parametrelerinde; batch 256, en fazla 100 epoch, patience 6, min_delta 0.05 çevrim, gradient clip 1. Scheduler yok. Başlık Dense16 → ReLU → Dropout 0.2 → Linear1. Katmanlar arasında ek dropout yok. Motor dengeli standartlaştırılmış hedef MSE değeri; skorlar ters dönüşüm sonrası çevrim biriminde motor dengeli RMSE/MAE.','',
'İç seçimden sonra seçilen üç en iyi epochun medyanıyla dış eğitim motorlarında sıfırdan refit yapıldı. Test aşamasında bu mevcut refit modelleri doğrudan kullanıldı; yeni eğitim, optimizer seçimi veya scaler fit yapılmadı.','',
'## Veri ayrımı ve ön işleme','',
'| Özellik | FD001 | FD002 |','|---|---|---|',
'| Eğitim motoru |100|260|','| Dış eğitim / değerlendirme |80 / 20|208 / 52|','| Resmî test motoru |100|259|','| Giriş sensörü |14|17|','| Normalizasyon |Eğitim motorlarının ham satırlarına StandardScaler|Eğitim motorlarına fit edilen K-Means ile 6 koşul + condition-wise z-score|','| 40’tan kısa test geçmişi |4 motor|12 motor|','',
'FD002’de sensör 1,5,18,19 çıkarıldı; giriş 2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21 sırasındadır. Her inner fold ve dış refit için ön işleme yeniden yalnız ilgili eğitim motorlarında öğrenildi. Koşullara göre çevrimler birleştirilmedi; gerçek zaman sırası korundu.','',
'## Eğitim verisindeki dış çapraz doğrulama','',
'Bu tablo motor başına birçok stride5 penceresi üzerinde elde edilen dış-fold sonuçlarını gösterir. Resmî test sonucu değildir. ± beş tohumun örnek standart sapmasıdır.','',
'| Küme | Model | Dış RMSE | Dış MAE | İç train–validation farkı |','|---|---|---:|---:|---:|']
for ds in ['fd001','fd002']:
 for arch,name in zip(archs,names):
  s=json.loads((r/f'results/{ds}/lstm_attention_163216'/arch/'summary.json').read_text())[0]
  lines.append(f"|{ds.upper()}|{name}|{s['rmse_mean']:.3f} ± {s['rmse_std']:.3f}|{s['mae_mean']:.3f} ± {s['mae_std']:.3f}|{s['gap']:.3f}|")
lines+=['','## Resmî test: motor başına son gözlem','',
'Her deneyin 25 mevcut modeli testte ayrı değerlendirilir. Önce her tohumdaki beş modelin skorları aritmetik ortalanır; sonra beş tohumun ortalaması ve standart sapması raporlanır. Bu bir ensemble tahmin skoru veya tek bir final modelin skoru değildir. Fold modelleri bağımsız tekrar sayılmaz. Teste göre model/ayar seçilip yeniden eğitim yapılmadı.','',
'| Küme | Model | Son gözlem RMSE | Son gözlem MAE | Stride5 test RMSE |','|---|---|---:|---:|---:|']
for ds in ['fd001','fd002']:
 for arch,name in zip(archs,names):
  t=pd.read_csv(r/f'results/{ds}/lstm_attention_163216'/arch/'official_test/summary.csv').set_index('scope');s=t.loc['official_last'];g=t.loc['stride5']
  lines.append(f"|{ds.upper()}|{name}|{s.rmse_mean:.3f} ± {s.rmse_std:.3f}|{s.mae_mean:.3f} ± {s.mae_std:.3f}|{g.rmse_mean:.3f} ± {g.rmse_std:.3f}|")
lines+=['','Son gözlem hedefleri resmî RUL dosyasından alınır ve 125 ile sınırlandırılır. Stride5 için ara pencere hedefi = resmî son RUL + son gözlem çevrimi − pencere bitiş çevrimi; ardından cap125. Son gözlem stride5 ızgarasında değilse yalnız son-gözlem tablosunda değerlendirilir. Kısa test geçmişleri son-gözlem için ilk gözlem sola tekrarlanarak tamamlanır; stride5 tablosuna alınmaz. Hiçbir tahmin kırpılmaz.','',
'## Bulguların yorumu','',
'- FD001 dış CV’de sade LSTM+Flatten en düşük ortalama RMSEye sahipti. Resmî testte son konum modeli daha düşük hata verdi. CV pencereleri ile son gözlem test örneklemi farklı olduğundan sıralamanın aynı olması zorunlu değildir.',
'- FD002 dış CV’de son konum 15.001, sade Flatten 15.096 ve attention+Flatten 15.187 RMSE verdi. Bu üç değer birbirine yakındır; istatistiksel anlamlılık testi yapılmadan büyük bir üstünlük iddiası kurulmaz.',
'- FD002 resmî testte son konum modelinin RMSE değeri13.428 ve MAE’si 9.999 ile dört deneyin en düşük ortalamasıdır. Pooling modeli 14.914 RMSE ve 11.095 MAE ile daha zayıftır. Bu gözlem sonrasında ayarlar değiştirilmedi.',
'- Pooling FD002’de daha büyük iç fark 2.287 ve en iyi epoch sonrası ortalama kötüleşme 0.901 çevrim gösterdi. Diğer üç modelin iç farkları 1.063–1.252 aralığındadır. Erken durdurma seçilen 75 iç koşunun tamamında devreye girmiştir; bu, overfittingin tamamen ortadan kalktığı anlamına gelmez.',
'- Veri kümelerinin motor sayısı, çalışma koşulları, sensör seçimi ve ön işlemesi farklıdır. FD001–FD002 farkı yalnız mimarinin etkisi gibi yorumlanamaz.',
'- Model başlığı kapasitesi de değişir: Flatten 640 girdi; pooling/son konum 16 girdi. Attention etkisi tek başına tüm farkı açıklamaz.','',
'## FD002 koşul bazlı hata','',
'Koşul, RUL hedefinin ait olduğu son çevrimden alınır. Her motor–koşulun MSE değeri kendi pencerelerinde hesaplanır; sonra motorlar eşit ağırlıklandırılır. Eğitim foldlarından gelen koşul merkezlerinin eşleşmesi doğrulanmıştır.','',
'Son gözlem testinde C3, dört modelde de en yüksek ortalama RMSE’yi gösterir. Son konum modelinde C3 RMSE 16.755, C4 RMSE 10.572’dir. Ancak C3’te 32, C4’te 42 motor vardır; motor/bozulma düzeyi dağılımları farklı olabilir. Nitekim bütün stride5 test pencerelerinde son konum modelinin en yüksek koşul hatası C4’tedir (16.222). Bu nedenle “C3 her durumda daha zordur” şeklinde nedensel bir sonuç çıkarılmamalıdır.','',
'![FD002 koşul bazlı resmî test](../results/fd002/lstm_attention_163216/official_test_condition_errors.png)','',
'## Doğrulama ve dosyalar','',
'FD002 için 600 iç eğitim + 100 refit tamamlandı; 700 checkpoint tekrar yüklendi. Scaler, hedef standardizasyonu, motor ayrımları, epoch seçimi ve dış tahminler yeniden hesaplandı. Test aşaması her kümede 100 mevcut checkpoint üzerinden çıkarım yaptı; sıfır yeni eğitim. CSV’den genel ve FD002 koşul metrikleri yeniden hesaplandı (float32 CSV yuvarlaması için 1e-5 çevrim tolerans). Dört kaynak/gradient/normalizasyon/pencere testi geçti. SHA256 kayıtları ve notebooklar sonuç klasörlerindedir. SHAP/LIME bu çalışmanın parçası değildir.','',
'- [FD001 test raporu](../results/fd001/lstm_attention_163216/OFFICIAL_TEST_REPORT.md)',
'- [FD002 eğitim karşılaştırması](../results/fd002/lstm_attention_163216/REPORT.md)',
'- [FD002 test raporu](../results/fd002/lstm_attention_163216/OFFICIAL_TEST_REPORT.md)',
'- [FD002 kaynak kod ve çalıştırma](../experiments/fd002/lstm_attention_163216/README.md)']
p=r/'reports/lstm_attention_fd001_fd002.md';p.parent.mkdir(exist_ok=True);p.write_text('\n'.join(lines)+'\n')
