# Gradient Boosting

[Veriyi hazırlayın](../README.md#kurulum-ve-veriyi-hazırlama). [Hazır sonuçları](../GENEL_SONUCLAR.md) incelemek için eğitim gerekmez.

## Yerel çalıştırma

Aşağıdaki komutları `08_gradient_boosting/` klasöründe çalıştırın. Her kümenin ilk komutu eğitim başlatır. Eğitim tamamlandıysa o satırı atlayın. Eğitim doğrulamasında kayıtları üreten kod sürümünü kullanın.

### FD001

```bash
python src/fd001_gradient_boosting.py --jobs 4
python scripts/verify.py FD001
python scripts/official_test.py FD001
python scripts/verify_official.py FD001
```

### FD002

```bash
python src/train_subset.py FD002 --jobs 4
python scripts/verify.py FD002
python scripts/official_test.py FD002
python scripts/verify_official.py FD002
```

### FD004

```bash
python src/train_subset.py FD004 --jobs 4
python scripts/verify.py FD004
python scripts/official_test.py FD004
python scripts/verify_official.py FD004
```

FD001 eğitim kayıtları `runs/results/`, modelleri `runs/models/` altındadır. FD002 ve FD004 aynı dizinlerin `fd002/` ve `fd004/` alt klasörlerini kullanır. `verify.py` parametresiz çalıştırıldığında FD001'i denetler. FD001 tanı grafiği ve doğrulama özeti `runs/report/` altına yazılır.

## Yerel karşılaştırma

Resmî test çıktıları `runs/fd00X/official_test/` altında tutulur. Test tahminleri zaten varsa yalnızca her kümenin `verify_official.py` komutunu çalıştırın. Ardından üç kümenin sonuçlarını karşılaştırın.

```bash
python scripts/compare_subsets.py
```

Her çalıştırma `runs/local_reports/` altında UTC tarih ve saatiyle başlayan benzersiz bir klasör açar. `COMPARISON.md` son gözlem tablosunu, `dataset_comparison.csv` ayrıca beş çevrim aralıklı sonuçları içerir. Eksik veya doğrulamadan sonra değişmiş test kayıtlarıyla tablo üretilmez. Hazır `results/` klasörü ve önceki karşılaştırmalar korunur.
