# Sürekli öğrenme 1 — Sabit FD001 ölçekleyicileri

[Altı yöntemin karşılaştırması](02_birlesik_ve_oncelikli_replay/reports/SIX_METHOD_COMPARISON.md) · [Resmî test ve unutma sonuçları](03_resmi_test/reports/REPORT.md)

Her zincir FD001 → FD002 → FD003 → FD004 sırasını izler. Dört görevde de FD001’in 14 sensörü ve ilgili FD001 eğitim bölmesinde öğrenilen sensör ve hedef ölçekleyicileri kullanılır.

## Yöntemler ve hazır sonuçlar

| Bölüm | Kapsam | Hazır sonuçlar |
| --- | --- | --- |
| [Temel yöntemler](01_temel_yontemler/) | CL01 ardışık ince ayar, CL02 çevrimiçi EWC, CL03 eşit olasılıklı replay | [Dış doğrulama](01_temel_yontemler/reports/REPORT.md) · [Notebook](01_temel_yontemler/reports/RESULTS.ipynb) |
| [Birleşik ve öncelikli replay](02_birlesik_ve_oncelikli_replay/) | CL04 EWC ve eşit olasılıklı replay, CL06 hata önceliği, CL07 unutma önceliği | [Dış doğrulama](02_birlesik_ve_oncelikli_replay/reports/REPORT.md) · [Altı yöntemin karşılaştırması](02_birlesik_ve_oncelikli_replay/reports/SIX_METHOD_COMPARISON.md) |
| [Resmî test](03_resmi_test/) | Her aşamada görülen görevlerde son gözlem ve beş çevrim aralıklı pencere değerlendirmesi | [Test raporu](03_resmi_test/reports/REPORT.md) · [Notebook](03_resmi_test/RESULTS.ipynb) |

## Başlangıç kayıtları

Hazır raporları okumak için eğitim gerekmez. Yerel deney için [veriyi hazırlayın](../README.md) ve [FD001 CNN Self-Attention Last eğitimini](../04_cnn_attention/scripts/cnn_attention/README.md) tamamlayın. İki sürekli öğrenme deneyinde de aynı başlangıç kayıtlarını kullanabilirsiniz.

Tüm komutları etkin Python ortamında `09_surekli_ogrenme/` klasöründen çalıştırın. Döngüler için Bash veya Windows’ta Git Bash kullanın. Bir adım hata verirse sonraki adıma geçmeyin.

```bash
python ../04_cnn_attention/task1.py
```

Bu kontrol eğitim başlatmadan 75 iç ve 25 dış kaydı doğrular. Başlangıç kayıtlarını değiştirirseniz yarım kalan zincire devam etmeyin.

## Eğitim

İlk grup CL01, CL02 ve CL03’ü, ikinci grup CL04, CL06 ve CL07’yi çalıştırır. Her grupta `preflight.py` kısa eğitim denemeleri yapar. `run.py` sonraki görevleri eğitir. Tamamladığınız gruba ait iki satırı atlayın.

```bash
python 01_temel_yontemler/preflight.py
python 01_temel_yontemler/run.py
python 02_birlesik_ve_oncelikli_replay/preflight.py
python 02_birlesik_ve_oncelikli_replay/run.py
```

## Eğitim sonrası doğrulama ve raporlar

Aşağıdaki adımlar eğitim başlatmaz. Her grubun `verify.py` betiği o grubun `results/` dizininden kayıtlı model durumlarını yükler, değerlendirme metriklerini yeniden hesaplar ve grup klasörüne `verification.json` yazar. Yalnızca bir grup tamamlandıysa o grubun satırını çalıştırın.

```bash
python 01_temel_yontemler/verify.py
python 02_birlesik_ve_oncelikli_replay/verify.py
```

Doğrulanan grupların raporlarını üretin. `replay_audit.py` örnekleme sıklıklarını inceler. `verify_replay.py` ikinci grubun örneklemelerini yeniden hesaplar. Altı yöntemi karşılaştırmak için her iki grubun raporları ve ikinci grubun `runs/local_reports/replay_verification.json` kaydı hazır olmalıdır.

```bash
python 01_temel_yontemler/report.py
python 01_temel_yontemler/diagnostics.py
python 01_temel_yontemler/replay_audit.py
python 02_birlesik_ve_oncelikli_replay/report.py
python 02_birlesik_ve_oncelikli_replay/diagnostics.py
python 02_birlesik_ve_oncelikli_replay/verify_replay.py
python 02_birlesik_ve_oncelikli_replay/compare_six.py
```

## Resmî test

İki grubun doğrulaması tamamlandıktan sonra kayıtlı modellerle tahmin üretin. Tüm yöntemler başarılı olduğunda `report.py` tahminleri ve metrikleri doğrular. Bu adımlar modeli yeniden eğitmez.

```bash
for yontem in CL01_finetuning CL02_online_ewc CL03_uniform_replay CL04_ewc_uniform_replay CL06_residual_priority_replay CL07_forgetting_priority_replay; do
  python 03_resmi_test/evaluate.py --method "$yontem" || break
done
```

```bash
python 03_resmi_test/report.py
```

Test kayıtları `03_resmi_test/results/`, yerel özet ise `03_resmi_test/runs/local_reports/summary.csv` yolundadır. Rapor komutları ilgili bölümün `runs/local_reports/` dizinini günceller. Yayımlanmış `reports/` dizinleri korunur. [İkinci deneyle karşılaştırma](../sürekli_ögrenme2/README.md) için bu yerel test raporunu saklayın.
