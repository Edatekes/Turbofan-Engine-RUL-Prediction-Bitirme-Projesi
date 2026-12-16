# GRU

[Veriyi hazırlayın](../README.md#kurulum-ve-veriyi-hazırlama). [Hazır sonuçları](../GENEL_SONUCLAR.md) incelemek için eğitim gerekmez.

## Deneyler ve hazır sonuçlar

| Küme | Deney kodu | Dış doğrulama | Resmî test |
| --- | --- | --- | --- |
| FD001 | [Eğitim](src/train_fd001.py) · [Doğrulama](scripts/verify_fd001.py) | [Tohum bazında](results/fd001/seed_scores.csv) | [Test özeti](results/fd001/official_test/summary.csv) |
| FD002 | [Eğitim](src/train_fd002.py) · [Doğrulama](scripts/verify_fd002.py) | [Tohum bazında](results/fd002/seed_scores.csv) | [Test özeti](results/fd002/official_test/summary.csv) |
| FD004 | [Eğitim](src/train_fd004.py) · [Doğrulama](scripts/verify_fd004.py) | [Tohum bazında](results/fd004/seed_scores.csv) | [Test özeti](results/fd004/official_test/summary.csv) |

[Üç kümenin karşılaştırması](results/official_test_comparison.csv)

FD004 eğitim kayıtlarını doğrulamak için her motor bölmesinin ön işleme dosyaları gerekir. Henüz oluşturmadıysanız depo kökünden bir kez çalıştırın.

```bash
python 02_eda_ve_on_isleme/scripts/fd003_fd004/prepare.py --subset FD004
```

## Yerel çalıştırma

Aşağıdaki komutları `06_gru/` klasöründe çalıştırın. Her kümenin ilk komutu eğitim başlatır. Eğitim tamamlandıysa o satırı atlayın. Eğitim doğrulamasında kayıtları üreten kod sürümünü kullanın.

### FD001

```bash
python src/train_fd001.py --workers 4
python scripts/verify_fd001.py
python scripts/report_fd001.py
python scripts/official_test.py FD001
python scripts/verify_official.py FD001
```

### FD002

```bash
python src/train_fd002.py --workers 4
python scripts/verify_fd002.py
python scripts/report_fd002.py
python scripts/official_test.py FD002
python scripts/verify_official.py FD002
```

### FD004

```bash
python src/train_fd004.py --workers 4
python scripts/verify_fd004.py
python scripts/report_fd004.py
python scripts/official_test.py FD004
python scripts/verify_official.py FD004
```

Eğitim ve tanı raporları `runs/fd00X/` altında bulunur. FD004 raporu diğer kümelerin çıktılarını gerektirmez.

## Yerel karşılaştırma

Resmî test çıktıları `runs/fd00X/official_test/` altında tutulur. Test tahminleri zaten varsa yalnızca her kümenin `verify_official.py` komutunu çalıştırın. Ardından üç kümenin sonuçlarını karşılaştırın.

```bash
python scripts/compare_subsets.py
```

Her çalıştırma `runs/local_reports/` altında UTC tarih ve saatiyle başlayan benzersiz bir klasör açar. `COMPARISON.md` son gözlem tablosunu, `dataset_comparison.csv` ayrıca beş çevrim aralıklı sonuçları içerir. Eksik veya doğrulamadan sonra değişmiş test kayıtlarıyla tablo üretilmez. Hazır `results/` klasörü ve önceki karşılaştırmalar korunur.
