# CNN–LSTM hibritleri

[FD001 sonuçları](fd001/REPORT.md) · [FD002 sonuçları](fd002/COMPARISON.md) · [Genel sonuçlar](../GENEL_SONUCLAR.md)

Hazır sonuçları incelemek için eğitim gerekmez. Yerel deney için [veri hazırlığını](../README.md) tamamlayın ve aşağıdaki komutları etkin Python ortamında `10_cnn_lstm_hibrit/` klasöründen çalıştırın.

## Mimariye göre hazır sonuçlar

| Mimari | FD001 | FD002 |
| --- | --- | --- |
| Sıralı | [Dış doğrulama](fd001/01_sirali/results/reports/sirali.md) · [Resmî test](fd001/01_sirali/results/official_test/report.md) | [Dış doğrulama](fd002/01_sirali/results/reports/sirali.md) · [Resmî test](fd002/01_sirali/results/official_test/report.md) |
| Paralel | [Dış doğrulama](fd001/02_paralel/results/reports/paralel.md) · [Resmî test](fd001/02_paralel/results/official_test/report.md) | [Dış doğrulama](fd002/02_paralel/results/reports/paralel.md) · [Resmî test](fd002/02_paralel/results/official_test/report.md) |
| Paralel + FRM | [Dış doğrulama](fd001/03_paralel_frm/results/reports/paralel_frm.md) · [Resmî test](fd001/03_paralel_frm/results/official_test/report.md) | [Dış doğrulama](fd002/03_paralel_frm/results/reports/paralel_frm.md) · [Resmî test](fd002/03_paralel_frm/results/official_test/report.md) |
| Paralel + CBAM | [Dış doğrulama](fd001/04_paralel_cbam/results/reports/paralel_cbam.md) · [Resmî test](fd001/04_paralel_cbam/results/official_test/report.md) | [Dış doğrulama](fd002/04_paralel_cbam/results/reports/paralel_cbam.md) · [Resmî test](fd002/04_paralel_cbam/results/official_test/report.md) |

## Deney betikleri

| Mimari | FD001 betikleri | FD002 betikleri |
|---|---|---|
| Sıralı | [01_sirali](fd001/01_sirali/scripts/) | [01_sirali](fd002/01_sirali/scripts/) |
| Paralel | [02_paralel](fd001/02_paralel/scripts/) | [02_paralel](fd002/02_paralel/scripts/) |
| Paralel + FRM | [03_paralel_frm](fd001/03_paralel_frm/scripts/) | [03_paralel_frm](fd002/03_paralel_frm/scripts/) |
| Paralel + CBAM | [04_paralel_cbam](fd001/04_paralel_cbam/scripts/) | [04_paralel_cbam](fd002/04_paralel_cbam/scripts/) |

Örnek FD002 sıralı modeli içindir. Diğer deneylerde hem betik yolunda hem de `--out` değerinde küme ve mimari adını değiştirin. Her deney için ayrı bir dizin kullanın ve tüm adımlarda o dizini koruyun.

## Eğitim

Eğitim tamamlandıysa bu bloğu atlayın. `preflight` kısa eğitim denemeleri yapar. `run` tam eğitimden sonra doğrulamayı çalıştırır ve rapor oluşturur.

```bash
python fd002/01_sirali/scripts/pipeline.py preflight --out runs/fd002/01_sirali
python fd002/01_sirali/scripts/pipeline.py run --out runs/fd002/01_sirali
```

## Tamamlanmış eğitimi yeniden doğrulama

Kayıtlı modelleri, ölçekleyicileri ve dış değerlendirme tahminlerini eğitim başlatmadan yeniden denetlemek için çalıştırın.

```bash
python fd002/01_sirali/scripts/pipeline.py verify --out runs/fd002/01_sirali
```

## Resmî test

Doğrulamadan sonra `final-test` kayıtlı dış modelleri kullanır. Eğitim başlatmaz. Sonuçları eğitim klasörünün altındaki `official_test/` dizinine yazar.

```bash
python fd002/01_sirali/scripts/pipeline.py final-test --out runs/fd002/01_sirali
```

## Yerel karşılaştırma

İlgili kümenin dört mimarisi için resmî test tamamlandığında o kümeye ait satırı çalıştırın. İki komut da eğitim başlatmaz.

```bash
python report_comparison.py --source local
python fd002/compare.py
```

FD001 komutu yalnızca yerel kayıtları okur ve çıktıları `runs/fd001/comparison_local/` altına yazar. FD002 komutu `runs/fd002/comparison.csv` ve `runs/fd002/COMPARISON.md` dosyalarını üretir. Tekrar çalıştırma yerel raporları günceller. Yayımlanmış sonuçlar kendi küme klasörlerinde kalır.
