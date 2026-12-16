# Deneyleri yeniden çalıştırma

Bu kılavuz tam eğitim içindir. Hiperparametre aramasını atlamak için [refit kılavuzunu](11_refit/README.md) izleyin. Refit komutlarını `11_refit/` klasöründe çalıştırın. Ana projenin `pytest` kontrolü refit klasörünü kapsamaz. Refit dosyalarını ve seçim kayıtlarını eğitim başlatmadan doğrulamak için bu klasörde `python run.py verify` komutunu çalıştırın.

Önce [kurulum ve veri hazırlığını](README.md) tamamlayın. Her kod bloğu depo kökünde başlar. Linux’ta Bash, Windows’ta Git Bash kullanın ve hata alınırsa sonraki adıma geçmeyin. Python'un doğrulama kontrollerini kapatan `-O` seçeneğini kullanmayın. Eğitimler uzun sürebilir. Bazı `preflight` komutları da kısa eğitim yapar. Yalnızca sonuçları okumak için [genel tabloyu](GENEL_SONUCLAR.md) açın.

Yeniden üretim için ayrı bir çalışma kopyası kullanın. Farklı koşuların çıktılarını birleştirmeyin. Ortam ve donanım değişirse süreler, ağırlıklar ve sayısal sonuçlar değişebilir.

## Notebook dosyalarını koruma

Rapor betikleri mevcut notebook'u değiştirmez. Eksikse sonuçları gösteren bir notebook oluşturur. EDA çalıştırıcısı mevcut defterleri bellekte çalıştırır. Değişiklikleri deftere yazmak için ilgili rapor komutuna `--rebuild-notebook` ekleyin. Bu seçenekte mevcut dosya aynı dizindeki `.notebook-backups/` klasörüne benzersiz bir adla yedeklenir. Yedekler yereldir. Önceki deftere dönmek için yedek kopyayı eski adıyla geri yükleyin.

```bash
python 09_surekli_ogrenme/01_temel_yontemler/report.py --rebuild-notebook
```

Bu örnek tamamlanmış yerel eğitim kayıtlarını gerektirir. Rapor oluşturma eğitim başlatmaz. CNN, LSTM ve hibrit eğitim betiklerinde bu seçenek yalnızca `report` adımıyla kullanılabilir. Raporlar CSV, görsel ve Markdown çıktılarını yenileyebildiği için yerel deneylerde ayrı çalışma kopyası kullanın. Yeni paket sürümünde eski ön kontrol kaydı geçerli olmayabilir. Tamamlanmış deneylerin raporları için yeniden eğitim gerekmez.

## Bağımsız modeller

- [CNN ve sürekli öğrenme için FD001 başlangıcı](04_cnn_attention/scripts/cnn_attention/README.md)
- [LSTM](05_lstm_attention/README.md) ve [GRU](06_gru/README.md) için ilgili klasörün içinden çalıştırılacak komutlar kendi sayfalarındadır.

### SVR ve Gradient Boosting

Her bloğu ayrı çalıştırın. FD001 için tam eğitim iç doğrulamayla başlar. `--refit-only` seçeneği ayrıntılı geçmiş kayıtlar gerektirdiği için burada kullanılmaz.

```bash
set -e
cd 07_svr
python src/fd001_svr.py --jobs 4
python scripts/official_test.py FD001 --model-dir runs/models
python src/train_subset.py FD002 --jobs 4
python scripts/official_test.py FD002 --model-dir runs/models/fd002
python src/train_subset.py FD004 --jobs 4
python scripts/official_test.py FD004 --model-dir runs/models/fd004
cd ..
```

```bash
set -e
cd 08_gradient_boosting
python src/fd001_gradient_boosting.py --jobs 4
python scripts/official_test.py FD001 --model-dir runs/models
python src/train_subset.py FD002 --jobs 4
python scripts/official_test.py FD002 --model-dir runs/models/fd002
python src/train_subset.py FD004 --jobs 4
python scripts/official_test.py FD004 --model-dir runs/models/fd004
cd ..
```

### CNN–LSTM

Aşağıdaki örnekte küme `fd002`, mimari `01_sirali`. Her iki kümede de (`fd001`, `fd002`) diğer seçenekler `02_paralel`, `03_paralel_frm` ve `04_paralel_cbam`.

```bash
set -e
cd 10_cnn_lstm_hibrit
for adim in preflight run verify final-test; do
  python fd002/01_sirali/scripts/pipeline.py "$adim" --out runs/fd002/01_sirali
done
cd ..
```

FD001 karşılaştırmasını depo kökünden çalıştırın.

```bash
python 10_cnn_lstm_hibrit/report_comparison.py
```

Yerel mimari klasörü yoksa betik dört yayımlanmış deneyin seçim, iç doğrulama ve resmî test kayıtlarını kullanır. Herhangi bir yerel mimari klasörü varsa dördünün de `10_cnn_lstm_hibrit/runs/fd001/` altında tamamlanmış olmasını bekler. Eksik yerel kayıtları yayımlanmış dosyalarla tamamlamaz. Kaynağı doğrudan seçmek için `--source published` veya `--source local` ekleyin.

Çıktılar seçilen kaynağa göre `10_cnn_lstm_hibrit/runs/fd001/comparison_published/` veya `comparison_local/` içine yazılır. [Yayımlanmış FD001 raporu](10_cnn_lstm_hibrit/fd001/REPORT.md) ve karşılaştırma defteri korunur.

FD002'nin dört mimarisi için de yukarıdaki döngüyü ilgili klasör adıyla tamamlayın. Her mimari için betik yolundaki ve `--out` içindeki adı birlikte değiştirin. Ardından depo kökünden karşılaştırmayı çalıştırın.

```bash
python 10_cnn_lstm_hibrit/fd002/compare.py
```

Betik `10_cnn_lstm_hibrit/runs/fd002/` içindeki dört yerel koşunun tahminlerini denetler. Aynı dizinde `comparison.csv` ve `COMPARISON.md` üretir. [Yayımlanmış karşılaştırma](10_cnn_lstm_hibrit/fd002/COMPARISON.md) korunur.

<a id="surekli"></a>
## Sürekli öğrenme

Önce [FD001 CNN Self-Attention Last](04_cnn_attention/scripts/cnn_attention/README.md) eğitimini tamamlayın. Her iki deney de aynı başlangıç kayıtlarını okur. Kontrol için depo kökünden `python 04_cnn_attention/task1.py` çalıştırın. Bu komut eğitim başlatmaz. Kayıtları değiştirdikten sonra yarım kalan bir zincire devam etmeyin.

FD001 ilk görevdir. Her zincir eşleşen modelden FD002, FD003 ve FD004 ile sırayla devam eder. Resmî test sonuçları model seçimine katılmaz. Sabit ölçekleme ve göreve özgü ölçekleme ayrı dizinlere yazılır.

Her iki deneyde de raporlar, grafikler ve yerel notebook’lar ilgili alt bölümün `runs/local_reports/` klasörüne yazılır. Örneğin ilk deneyin yerel resmî test özeti `09_surekli_ogrenme/03_resmi_test/runs/local_reports/summary.csv` dosyasıdır. Yeniden çalıştırma yerel tabloları ve grafikleri günceller. `--rebuild-notebook` yalnızca yerel notebook’u yedekleyip yeniler. Teslimdeki `reports/` klasörleri ve notebook’lar korunur.

`verify_replay.py` kaydedilmiş örneklemeleri yeniden hesaplar. Tamamlandığında `02_birlesik_ve_oncelikli_replay/runs/local_reports/replay_verification.json` oluşur. Ardından `compare_six.py` iki grubun yerel raporlarını karşılaştırır. İlk iki grubun notebook’larını aşağıdaki tanı ve karşılaştırma komutları bittikten sonra açın.

### Sabit FD001 ölçekleme

```bash
set -e
cd 09_surekli_ogrenme
for grup in 01_temel_yontemler 02_birlesik_ve_oncelikli_replay; do
  python "$grup/preflight.py"
  python "$grup/run.py"
  python "$grup/verify.py"
  python "$grup/report.py"
  python "$grup/diagnostics.py"
done
python 01_temel_yontemler/replay_audit.py
python 02_birlesik_ve_oncelikli_replay/verify_replay.py
python 02_birlesik_ve_oncelikli_replay/compare_six.py
for yontem in CL01_finetuning CL02_online_ewc CL03_uniform_replay CL04_ewc_uniform_replay CL06_residual_priority_replay CL07_forgetting_priority_replay; do
  python 03_resmi_test/evaluate.py --method "$yontem"
done
python 03_resmi_test/report.py
cd ..
```

### Göreve özgü sensör ölçekleme

`check_inputs.py` model eğitmeden motor bölmelerini ve dönüşümleri kontrol eder. FD002 ölçeklemesini yalnızca ilgili eğitim motorlarıyla yeniden hesaplayarak doğrular. Son satırdaki karşılaştırma betiği iki deneyin yerel resmî test tablolarını okur. Önce yukarıdaki altı yöntemin resmî test raporunu üretin.

```bash
set -e
cd sürekli_ögrenme2
python 01_temel_yontemler/check_inputs.py
python 01_temel_yontemler/run.py
python 01_temel_yontemler/verify.py
python 01_temel_yontemler/report.py
python 01_temel_yontemler/replay_audit.py
for yontem in CL01_finetuning CL02_online_ewc CL03_uniform_replay; do
  python 02_resmi_test/evaluate.py --method "$yontem"
done
python 02_resmi_test/report.py
python 02_resmi_test/compare.py
cd ..
```

## Doğrulama kapsamı

[Veriyi indirdikten](README.md) sonra depo kökünden teslim kontrollerini çalıştırın.

```bash
python -m pytest -q -rs
```

Pytest tüm `test_*.py` dosyalarını tarar. Hibritlerin `scripts/test_inference.py` dosyaları resmî tahmin komutlarıdır. Aynı adlı Python modülleri içeren paketler ayrı süreçlerde çalışır. Her alt sürecin sonucu kendi dosya adıyla gösterilir. Ana özette her alt süreç bir kontrol sayılır. Alt süreçteki hata ana komutu da başarısız kılar.

GRU ve SVR birim testleri küçük sentetik örnekler kullanır. Deney verisi üzerinde kısa eğitim ve kesintiden devam testlerini ayrıca çalıştırmak için `--run-fit-checks` seçeneği gerekir. Normal kontrol komutu deney eğitimi başlatmaz.

Temiz kurulumda üç ayrıntılı CNN kontrolü `SKIPPED` olarak görünür. Yalnızca ön kontrol yapılmışsa veya eğitim henüz bitmemişse ilgili eğitim kayıtları denetlenmez.

- **FD001** için pytest, `04_cnn_attention/runs/fd001/` altındaki `cnn_attention_comparison` ve `cnn_self_attention_last` paketlerini ayrı ayrı değerlendirir. Yalnızca bir paket tamamlanmışsa o paketi doğrular. İki paketin toplam 700 ağırlık kaydı yalnızca özgün tam arşiv denetiminde aranır.
- **FD002 ve FD004** için ilgili yerel eğitim tamamlandığında dış tahminler ve çalışma koşullarına göre hesaplanan skorlar denetlenir.
- **Sürekli öğrenme** için başlangıç ağırlıklarını kullanan testler, FD001 `cnn_self_attention_last` paketinin eğitim ve doğrulama kayıtlarını gerektirir. Bu testler için diğer FD001 paketini eğitmek gerekmez.

Tamamlanmış bir eğitimin gerekli kayıtları eksik veya bozuksa ya da nihai çıktılar bulunduğu hâlde tamamlanma kaydı yoksa doğrulama hata verir.

CNN doğrulaması kayıtlı ağırlıkları yükler, eğitim motorlarıyla ölçekleyicileri yeniden hesaplar ve dış tahminleri karşılaştırır. Farklı işlemcilerde kayan nokta hesapları için mutlak tolerans tahminlerde 0,001 çevrim, metriklerde 0,0001 çevrimdir. Ayrıntılar `repository_audit/` dizinine yazılır.

## Kesintiden sonra kilit kontrolü

GRU ve sürekli öğrenme işlemlerinde sistem kilidi süreç kapandığında bırakır. Kilit dosyasını silmeyin. CNN, LSTM ve hibrit paketlerinde `.run_lock` kalmışsa önce ilgili `scripts/pipeline.py` ile `status --out <çıktı_dizini>` çalıştırın. Eski işlemin kapandığından eminseniz aynı betikte `unlock --out <çıktı_dizini> --confirm-old-runtime-stopped` kullanın. Canlı süreç, farklı bilgisayar veya doğrulanamayan sahip kaydı varsa kilit korunur. Kaynak sürümü değişmiş yarım eğitimleri yeni koşuyla birleştirmeyin.

Deney paketlerindeki sabit dosya özetleri ve protokol kayıtları yayımlanan sonuçların izini tutar. Yeni bir yerel eğitimde başlangıç adayı, her dış bölme ve tohum için o eğitimde üretilen `selected_models.json` dosyasından okunur. Sabit bir öğrenme oranına göre klasör seçilmez.
