# Sürekli öğrenme 2 — Göreve özgü sensör ölçekleme

[Eğitim raporu](01_temel_yontemler/reports/REPORT.md) · [Resmî test sonuçları](02_resmi_test/reports/REPORT.md) · [Ölçekleme karşılaştırması](02_resmi_test/reports/COMPARISON.md)

CL01, CL02 ve CL03 yöntemleri FD001 → FD002 → FD003 → FD004 sırasını izler. FD001’in 14 sensörü ve hedef ölçekleyicisi sabittir. Her görevin sensör ölçekleyicisi ilgili bölmenin eğitim motorlarından öğrenilir. FD002 ve FD004’te ölçekleme çalışma koşuluna göre yapılır.

## Yöntemler ve hazır sonuçlar

| Bölüm | Kapsam | Hazır sonuçlar |
| --- | --- | --- |
| [Temel yöntemler](01_temel_yontemler/) | CL01 ardışık ince ayar, CL02 çevrimiçi EWC, CL03 eşit olasılıklı replay | [Dış doğrulama](01_temel_yontemler/reports/REPORT.md) · [Notebook](01_temel_yontemler/reports/RESULTS.ipynb) |
| [Resmî test](02_resmi_test/) | Her aşamada görülen görevlerde son gözlem ve beş çevrim aralıklı pencere değerlendirmesi | [Test raporu](02_resmi_test/reports/REPORT.md) · [Notebook](02_resmi_test/RESULTS.ipynb) |
| [Ölçekleme karşılaştırması](02_resmi_test/compare.py) | Aynı üç yöntemde sabit ve göreve özgü sensör ölçekleme | [Eşleşmiş sonuçlar](02_resmi_test/reports/COMPARISON.md) |

## Başlangıç ve girdi kontrolü

Hazır raporlar eğitim gerektirmez. Yerel deney için [veri hazırlığını](../README.md) ve [FD001 CNN Self-Attention Last eğitimini](../04_cnn_attention/scripts/cnn_attention/README.md) tamamlayın. Birinci sürekli öğrenme deneyinde kullandığınız FD001 kayıtları hazırsa aynı kayıtları kullanın. Yarım kalan zincirin başlangıç kayıtlarını değiştirmeyin.

Tüm komutları etkin Python ortamında `sürekli_ögrenme2/` klasöründen çalıştırın. Döngü için Bash veya Windows’ta Git Bash kullanın. Bir adım hata verirse sonraki adıma geçmeyin.

```bash
python ../04_cnn_attention/task1.py
python 01_temel_yontemler/check_inputs.py
```

İlk komut başlangıç modellerini ve ölçekleyicileri, ikinci komut motor bölmelerini ve sensör dönüşümlerini doğrular. İkisi de model eğitmez.

## Eğitim

Aşağıdaki komut FD001 başlangıç modellerini sırayla sonraki görevlere uyarlar. Eğitimi tamamladıysanız bu adımı atlayın.

```bash
python 01_temel_yontemler/run.py
```

## Eğitim sonrası doğrulama ve raporlar

`verify.py`, `01_temel_yontemler/results/` altındaki kayıtlı model durumlarını ve görev ölçekleyicilerini denetler, değerlendirme metriklerini yeniden hesaplar ve `01_temel_yontemler/verification.json` dosyasını oluşturur. Ardından raporu ve replay örnekleme analizini üretin. Bu komutlar eğitim başlatmaz.

```bash
python 01_temel_yontemler/verify.py
python 01_temel_yontemler/report.py
python 01_temel_yontemler/replay_audit.py
```

## Resmî test

Doğrulanan modellerle üç yöntemin tahminlerini üretin. Üçü de tamamlandığında `report.py` test kayıtlarını doğrular ve özetler. Yeniden eğitim yapılmaz.

```bash
for yontem in CL01_finetuning CL02_online_ewc CL03_uniform_replay; do
  python 02_resmi_test/evaluate.py --method "$yontem" || break
done
```

```bash
python 02_resmi_test/report.py
```

Test kayıtları `02_resmi_test/results/` altında, özet ise `02_resmi_test/runs/local_reports/summary.csv` dosyasındadır. Raporlar ilgili bölümün `runs/local_reports/` dizinini günceller. Yayımlanmış `reports/` dizinleri korunur.

## İki ölçekleme yöntemini karşılaştırma

Yalnızca bu adım için [birinci deneyin yerel resmî test raporu](../09_surekli_ogrenme/README.md) da gerekir. İki deneyin raporları hazır olduğunda aşağıdaki komut aynı yöntem, dış bölme ve tohumla çalışan zincirleri eşleştirir. Eğitim başlatmadan `02_resmi_test/runs/local_reports/COMPARISON.md` dosyasını üretir.

```bash
python 02_resmi_test/compare.py
```
