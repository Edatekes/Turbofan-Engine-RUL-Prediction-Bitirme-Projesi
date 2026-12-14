# GRU

[Veri hazırlığından](../README.md) sonra bu klasörde çalışın. Her kümenin testini kendi eğitimi tamamlandıktan sonra yapın.

```bash
python src/train_fd001.py --workers 4
python scripts/official_test.py FD001 --training-dir runs/fd001
python src/train_fd002.py --workers 4
python scripts/official_test.py FD002 --training-dir runs/fd002
python src/train_fd004.py --workers 4
python scripts/official_test.py FD004 --training-dir runs/fd004
```

Test çıktıları ilgili kümenin `runs/fd00X/official_test/` klasörüne yazılır. [Sonuçlar](../GENEL_SONUCLAR.md).
