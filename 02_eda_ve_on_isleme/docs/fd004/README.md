# FD004 — bağımsız EDA ve ön işleme

[Rapor](../../reports/fd004/eda.md) · [Kopyalanabilir tablolar](../../reports/fd004/report_ready_tables.md) · [Çalıştırılmış notebook](../../notebooks/fd004/01_eda_preprocessing.ipynb)

Veri bütünlüğü, motor/çevrim sırası, ömürler, operasyon ayarları, sensör varyansları, genel/koşul/motor bazlı korelasyonlar ve train/test dağılım farkları ayrı CSV dosyalarında `results/fd004/eda/` altındadır.

Ön işleme yöntemi: **condition_zscore (alternatif: healthy_baseline)**. Her yöntem için 5 dış × (3 iç + 1 refit) = 20 ayrı eğitim-fit dönüşüm; pencere40/stride5/RULcap125. Bütün21sensör korunur. Smoothing ve model eğitimi yok. FD001/FD002 listeleri otomatik taşınmadı.

```bash
.venv/bin/python scripts/fd003_fd004/eda.py --subset FD004
.venv/bin/python scripts/fd003_fd004/prepare.py --subset FD004
.venv/bin/python scripts/fd003_fd004/report.py --subset FD004
.venv/bin/python -m pytest -q tests/fd003_fd004/test_preprocessing.py
```

EDA ve prepare ayrı çıktılar üretir. `report.py` ikisi tamamlandıktan sonra çalıştırılır. Kayıtlı pencere indeksleri, ön işlemci durumları, fitted motor listeleri ve hash'ler `results/fd004/preprocessing/` içinde bulunur. Pencere tensörleri kaynak koddan yeniden oluşturulur; büyük yinelenen tensör dosyaları saklanmaz. Resmî testte kısa geçmişler raporlanır, padding veya tam test performansı iddiası yoktur.

```python
from fd003_fd004.pipeline import load_subset, make_folds, prepare_split
train = load_subset('FD004')
f = make_folds(train, 'FD004')['folds'][0]['inner_folds'][0]
preprocessor, train_windows, validation_windows = prepare_split(
    train, f['training_engines'], f['validation_engines'],
    method='condition_zscore')
# (X, pencere indeksleri/hedefler, kısa motor listesi)
```

`src` Python import yolunda olmalıdır (`PYTHONPATH=src`). Ortak FD002 kronolojik pencere ve altıkoşul sınıfı yalnız kod tekrarını önlemek için kullanılır; FD002 verisi, foldları veya öğrenilmiş parametreleri kullanılmaz. FD003/FD004 fold ve durumları tamamen ayrıdır.

Sensör seçimi ve ablation henüz tamamlanmış model kararı değildir. Öğrenilen seçim iç eğitim/doğrulama içinde yapılmalı. EDA fitleri veya resmî test bulguları üzerinden model seçmek dış değerlendirmeyi bağımsız kılmaz.
