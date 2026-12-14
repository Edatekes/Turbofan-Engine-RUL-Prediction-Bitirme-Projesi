# Deneyleri yeniden çalıştırma

Önce [kurulum ve veri hazırlığını](README.md) tamamlayın. Her kod bloğu depo kökünde başlar. Bash kullanın ve hata alınırsa sonraki adıma geçmeyin. Python'un doğrulama kontrollerini kapatan `-O` seçeneğini kullanmayın. Eğitimler uzun sürebilir. Bazı `preflight` komutları da kısa eğitim yapar. Yalnızca sonuçları okumak için [genel tabloyu](GENEL_SONUCLAR.md) açın.

Yeniden üretim için ayrı bir çalışma kopyası kullanın. Özellikle sürekli öğrenmede rapor komutları mevcut özetleri yerel sonuçlarla günceller. Farklı koşuların çıktılarını birleştirmeyin. Ortam ve donanım değişirse süreler, ağırlıklar ve sayısal sonuçlar değişebilir.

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

<a id="surekli"></a>
## Sürekli öğrenme

Önce [FD001 CNN Self-Attention Last](04_cnn_attention/scripts/cnn_attention/README.md) eğitimini tamamlayın. Her iki deney de aynı başlangıç kayıtlarını okur. Kontrol için depo kökünden `python 04_cnn_attention/task1.py` çalıştırın. Bu komut eğitim başlatmaz. Kayıtları değiştirdikten sonra yarım kalan bir zincire devam etmeyin.

FD001 ilk görevdir. Her zincir eşleşen modelden FD002, FD003 ve FD004 ile sırayla devam eder. Resmî test sonuçları model seçimine katılmaz. Sabit ölçekleme ve göreve özgü ölçekleme ayrı dizinlere yazılır.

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

FD002 normalizasyonunun etkisini tek başına ölçen ek deney için iki işçi ayrı bölme ve tohum çiftlerini işler. İkisi de tamamlanınca raporu oluşturun.

```bash
set -e
cd 09_surekli_ogrenme/04_fd002_normalizasyon
python src/experiment.py --worker 0
python src/experiment.py --worker 1
python report.py
cd ../..
```

### Göreve özgü sensör ölçekleme

`check_inputs.py` model eğitmeden motor bölmelerini ve dönüşümleri kontrol eder. FD002 ek deneyinin kaydı yoksa karşılaştırma için yalnızca ilgili eğitim motorlarından dönüşümü hesaplar. Son satırdaki karşılaştırma betiği sabit ölçekleme deneyinin rapor tablosunu okur. İki yerel koşuyu karşılaştırmak için önce yukarıdaki altı yöntemin raporunu üretin.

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

Veriyi hazırladıktan sonra aşağıdaki komutlarla veri işleme, test pencereleri ve GRU girdi kontrollerini çalıştırabilirsiniz. Bunlar deney eğitimini başlatmaz.

```bash
python -m pytest -q 02_eda_ve_on_isleme/tests
python -m pytest -q 04_cnn_attention/scripts/cnn_attention/tests 05_lstm_attention/scripts/lstm_attention/tests 06_gru/tests
```

Depodaki bazı testler tam eğitim arşivinin dosya özetlerini denetler. Örneğin `04_cnn_attention/tests/` altındaki arşiv kontrolleri için teslimde bulunmayan ara kayıtlar gerekir. Bazı sürekli öğrenme testleri de kısa eğitim çalıştırır. Bu yüzden depo genelinde tek bir pytest çağrısı yerine ilgili aşamanın kontrollerini kullanın.

Deney paketlerindeki sabit dosya özetleri ve protokol kayıtları yayımlanan sonuçların izini tutar. Yeni bir yerel eğitimde başlangıç adayı, her dış bölme ve tohum için o eğitimde üretilen `selected_models.json` dosyasından okunur. Sabit bir öğrenme oranına göre klasör seçilmez.
