# FD001 üzerinde dört CNN mimarisinin karşılaştırılması

Bu deneyde 40 çevrimlik sensör geçmişinden kalan faydalı ömür (RUL) tahmin edilir. Dört mimari, aynı motor bölmeleri ve rastgele tohumlarla değerlendirilir.

## Hazır sonuçlar

[Ortak karşılaştırma raporu](../../reports/fd001/cnn_attention_comparison.md) · [Son konum raporu](../../reports/fd001/cnn_self_attention_last.md) · [Çalıştırılmış sonuç notebook’u](../../notebooks/fd001/cnn_attention_results.ipynb) · [Resmî test raporu](../../results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md)

| Mimariler | Deney kodu ve ayarlar | Kayıtlı sonuçlar |
|---|---|---|
| CNN + Flatten, CNN + Self-Attention + Flatten, CNN + Self-Attention + Attention Pooling | [cnn_attention_comparison](../../experiments/fd001/cnn_attention_comparison/) | [Üç mimarinin sonuçları](../../results/fd001/cnn_attention_comparison/) |
| CNN + Self-Attention + son zaman konumu | [cnn_self_attention_last](../../experiments/fd001/cnn_self_attention_last/) | [Son konum sonuçları](../../results/fd001/cnn_self_attention_last/) |

Depoda deney ayarları, motor bölmeleri, sonuç özetleri, grafikler ve doğrulama kayıtları bulunur. Bunları incelemek için eğitim gerekmez. **Ağırlıklar, ölçekleyiciler, ayrıntılı eğitim geçmişleri ve model başına tahminler** yerel çalıştırma sırasında oluşturulur.

## Ortak deney yöntemi

- **Girdi** — 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20 ve 21 numaralı sensörler kullanılır. Eğitim, iç doğrulama ve dış değerlendirmede 40 çevrimlik pencereler 5 çevrim arayla alınır.
- **Motor ayrımı** — Beş dış bölmenin her birinde üç iç bölme kullanılır. Aynı bölmede eğitim ve doğrulama motorları ayrıdır. Rastgele tohumlar 101, 211, 307, 1001 ve 2030’dur.
- **Ölçekleme** — Her bölmede `StandardScaler` yalnızca eğitim motorlarının ham sensör satırlarına uydurulur. RUL 125 çevrimle sınırlandırılır. Hedef, eğitim pencerelerinden motorlara eşit ağırlık verilerek hesaplanan ortalama ve popülasyon standart sapmasıyla standartlaştırılır.
- **Değerlendirme** — Kayıp motor dengeli MSE’dir. Tahminler ters dönüşümle çevrim birimine çevrilir. RMSE ve MAE hesaplanırken her motora eşit ağırlık verilir. Resmî test verileri eğitim ve model seçiminde kullanılmaz.

### Mimari ve eğitim ayarları

| Bileşen | Ayar |
|---|---|
| CNN | 16 → 16 → 16 kanal, 5 → 3 → 3 çekirdek genişliği, soldan sıfır dolgusu, evrişim adımı 1 |
| Self-attention kullanılan modeller | 2 başlık, 16 boyut, dropout 0, artık bağlantı ve LayerNorm |
| Çıkış katmanları | Dense(16) → ReLU → Dropout(0,2) → Linear(1) |
| AdamW | Öğrenme hızı adayları 0,003 ve 0,0001, β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸ |
| Ağırlık azalması | İki veya daha fazla boyutlu parametrelerde 0,001, bias ve LayerNorm parametrelerinde 0 |
| Eğitim | CPU üzerinde 2 iş parçacığı, 256 örneklik mini yığınlar, gradyan kırpma sınırı 1 |
| İç doğrulama | En fazla 100 epoch, erken durdurma sabrı 6 epoch, minimum iyileşme 0,05 çevrim |

Öğrenme hızı zamanlayıcısı, veri artırma ve model birleştirme kullanılmaz.

Self-attention sonrasında Flatten kullanan mimari, 40 × 16 değeri tek vektöre dönüştürür. Son konum mimarisi yalnızca son zaman adımındaki 16 değeri alır. Böylece ilk tam bağlantılı katmanın girdi boyutu 640’tan 16’ya, toplam parametre sayısı 14.097’den 4.113’e düşer. Eğitim ve seçim yöntemi aynıdır. Katman boyutları değiştiği için aynı tohumla bile sonraki katmanların başlangıç değerleri farklı olabilir.

### Model seçimi ve yeniden eğitim

Her mimari için üç iç bölmedeki en iyi doğrulama RMSE değerlerinin ortalamasını en aza indiren öğrenme hızı seçilir. Seçilen adayın üç en iyi epoch sayısının medyanı, dış bölmedeki 80 eğitim motoruyla sıfırdan yapılacak eğitimin (refit) süresini belirler. Bu aşamada ölçekleyiciler yeniden hesaplanır ve ayrı bir erken durdurma uygulanmaz. İç seçimler dış değerlendirmeden önce tamamlanır.

İlk üç mimari için 450 iç eğitim ve 75 refit, son konum mimarisi için 150 iç eğitim ve 25 refit yapılır. **700 sayısı tam deneydeki toplam eğitim sayısıdır.** Depo bu eğitimlerin ağırlık dosyalarını içermez.

## Yerel çalıştırma

Önce [kurulum ve veri hazırlama](../../../README.md) adımlarını tamamlayın. Komutları depo kökünden çalıştırın. Eğitim betiği doğrulanmış `01_veri_yukleme/data/raw/CMAPSSData/train_FD001.txt` dosyasını okur.

### Eğitim

Yalnızca çalıştırmak istediğiniz deneyin komutlarını kullanın. `preflight` küçük eğitimlerle kesinti sonrası devamı ve kayıt bütünlüğünü sınar. `run` tam eğitimi yürütür, sonuçları doğrular ve rapor üretir. Kesinti sonrasında aynı `run` komutunu aynı çıktı diziniyle tekrarlayın. Betik tamamlanan kayıtların dosya özetlerini denetler ve kalan eğitime kayıtlı epoch üzerinden devam eder.

**İlk üç mimari**

```bash
python 04_cnn_attention/scripts/fd001/attention_experiment.py preflight --experiment cnn_attention_comparison --out 04_cnn_attention/runs/fd001/cnn_attention_comparison
python 04_cnn_attention/scripts/fd001/attention_experiment.py run --experiment cnn_attention_comparison --out 04_cnn_attention/runs/fd001/cnn_attention_comparison
```

**Son konum mimarisi**

```bash
python 04_cnn_attention/scripts/fd001/attention_experiment.py preflight --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
python 04_cnn_attention/scripts/fd001/attention_experiment.py run --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
```

### Tamamlanmış yerel eğitimi doğrulama

Yalnızca eğitimi tamamlanan deneyin satırını çalıştırın. `verify` yeni eğitim başlatmaz. `--out` eğitimde kullanılan dizinle aynı olmalıdır. Doğrulama kayıtları bu dizinin altındaki `repository_audit/` klasörüne yazılır.

```bash
python 04_cnn_attention/scripts/fd001/attention_experiment.py verify --experiment cnn_attention_comparison --out 04_cnn_attention/runs/fd001/cnn_attention_comparison
python 04_cnn_attention/scripts/fd001/attention_experiment.py verify --experiment cnn_self_attention_last --out 04_cnn_attention/runs/fd001/cnn_self_attention_last
```

`check` ve `--out` verilmeden çağrılan `verify`, tam eğitim arşivini `results/` altında arar. Depodaki özetlerle bu kontroller çalışmaz. Her deneyin `package_manifest.json` dosyası paket kimliğini, `provenance/imported_results_sha256.json` dosyası ise tam arşivin dosya özetlerini kaydeder.

Doğrulamada dosya özetleri, motor bölmeleri, aday ve epoch seçimleri ile ölçekleyiciler denetlenir. Farklı CPU ortamlarındaki float32 hesapları için mutlak tolerans tahminlerde 0,001 çevrim, metriklerde 0,0001 çevrimdir. İlk üç mimarinin 525 eğitimine ait [sayısal doğrulama kaydında](../../results/fd001/cnn_attention_comparison/repository_audit/numerical_reproduction.json) en büyük mutlak tahmin farkı yaklaşık 0,00006782 çevrimdir.

### Resmî test

[Resmî test ve yerel karşılaştırma kılavuzunu](../../scripts/cnn_attention/README.md) izleyin. İlk üç mimari için aynı `cnn_attention_comparison` eğitim dizinini, son konum için `cnn_self_attention_last` dizinini `--training-dir` ile belirtin. Her mimarinin test çıktılarını `04_cnn_attention/runs/test/fd001/` altında ayrı bir klasöre yazın.
