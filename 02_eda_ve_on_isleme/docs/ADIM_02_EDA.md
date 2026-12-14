# Adım 2 — EDA kaydı

FD001–FD004 eğitim verilerinin keşif analizi motor ömürlerini, çalışma koşullarını ve sensör dağılımlarını inceler.

## Kod ve çıktılar

| Çalışma | Kod / çıktı |
|---|---|
| Dört kümenin ortak EDA hesaplamaları | `src/cmapss_eda.py` |
| Eğitim motorlarının ham RUL etiketleri | `src/rul_labels.py` |
| Kümeler arası karşılaştırma | `src/eda_comparison.py` |
| Açıklamalar ve gömülü görseller | `notebooks/01_eda_cmapss.ipynb`–`05_eda_comparison.ipynb` |
| Grafikler, CSV tabloları, özetler | `results/eda_fd001/`–`eda_fd004/`, `results/eda_comparison/` |
| Ham RUL doğrulama manifestleri | `results/rul_labels/` |
| Gerçek notebook yürütme kaydı | `reports/eda_execution.json` |
| Python / notebook sonuç eşleşmesi | `reports/eda_validation.json` |

## Hesaplama düzeni

Veri yükleyicisi eğitim dosyalarının SHA-256 özetlerini doğrular. Etiketler ve EDA tabloları aynı motor ve çevrim anahtarlarını kullanır. Pencere uygunluk tablosu 20, 30, 40, 45, 50 ve 100 çevrim için yeterli geçmişe sahip örnekleri sayar.

## Tamamlanan doğrulamalar

- 20 test geçti: veri yükleme, ham RUL ve koşul hesaplamaları.
- Python akışı ve beş notebook baştan sona çalıştı; notebook'larda hata çıktısı yok.
- 36 PNG grafik üretildi; aynı grafikler notebook çıktılarında da yer alır.
- Python ve notebook çalıştırmalarının 81 tablo/özet dosyası SHA-256 düzeyinde eşleşti.
- Yalnız dört train dosyası açıldı; test dosyaları çıkarılmadı, resmî test hedefleri okunmadı.

## Ana bulgular

| Küme | Motor / satır | Koşul / arıza modu (veri tanımı) | Medyan ömür | Tam sabit sensör sayısı |
|---|---|---|---:|---:|
| FD001 | 100 / 20.631 | 1 / 1 | 199 | 6 |
| FD002 | 260 / 53.759 | 6 / 1 | 199 | 0 |
| FD003 | 100 / 24.720 | 1 / 2 | 220,5 | 5 |
| FD004 | 249 / 61.249 | 6 / 2 | 234 | 0 |

- Toplam 709 motor ve 160.359 eğitim satırı. Eksik veri veya tekrarlı motor/çevrim yok.
- FD001'de sensör 1, 5, 10, 16, 18, 19 sabit; sensör 6 yalnız iki değer alıyor.
  FD003'te sensör 10 sabit değil. Ortak bir eleme listesi seçilmedi.
- FD002/FD004'te altı grup yalnız üç çalışma ayarından elde edildi. Silhouette
  yaklaşık 0,997; bu değer arıza sınıflandırma başarısı değildir.
- FD002'de sensör 11–RUL Spearman ilişkisi ham veride yaklaşık −0,170,
  koşul içi z değerinde −0,714; FD004'te yaklaşık −0,177 ve −0,725.
  Bunlar normalizasyon hipotezi üretir; hangi ön işlemenin modelde daha iyi
  çalışacağını veya nedensel etkiyi kanıtlamaz.
- Erken–geç eşleştirmede FD002 için 1556/1560, FD004 için 1491/1494 motor/koşul
  çifti iki dönemde de mevcut. Diğer çiftler doldurulmadı.
- Eğitim RUL'si motorun son çevriminden hesaplandı. Bütün son etiketler sıfır,
  motor içindeki her adımda etiket bir azalıyor. Tavan uygulanmamış etiketler
  `data/processed/rul_labels/` altında yerel olarak saklanır; Git'e eklenmez.
- 100/125/150 tavanları yalnız karşılaştırıldı; hiçbir tavan seçilmedi.

## Yorum ve veri sızıntısı sınırları

Koşul içi z değerleri tüm eğitim verisinin betimsel istatistikleridir. İleride
kullanılacak ölçekleyici/koşul atayıcısı ayrıca yalnız ilgili eğitim motorlarında
fit edilmelidir. Göreli yaş ve RUL gerçek motor ömrünü kullanır; analiz içindir,
model özelliği olamaz. Arızadan önce kesilmiş test geçmişinden aynı formülle RUL
hesaplanamaz. Motor içi örtüşen pencereler bağımsız gözlem sayılmaz.

Sabit sensörlerde korelasyon tanımsızdır; NaN/grinin anlamı budur, sıfır korelasyon
değildir. Korelasyon hesaplarında görülen `ConstantInputWarning` bu durumu bildirir.
Sensör birimleri farklı olduğundan ham varyans büyüklüğüne göre önem sıralanmaz.

## Tekrar çalıştırma

Repo kökünde:

```bash
python -m venv .venv
source .venv/bin/activate
cd 02_eda_ve_on_isleme
python -m pip install -r requirements-eda.txt
python -m ipykernel install --prefix ../.venv --name python3 --display-name "Python 3"
python ../01_veri_yukleme/cmapss/loader.py --subset all
python src/cmapss_eda.py --subset all
python scripts/run_eda_notebooks.py
python -m pytest -q
```

Tek küme için `python src/cmapss_eda.py --subset FD001`; dört küme hazırsa yalnız
karşılaştırma için `python src/eda_comparison.py` kullanılabilir. Notebook'lar
01–04, ardından 05 sırasıyla çalışır. Yeniden çalıştırma bu adımın aynı adlı
üretilmiş çıktılarının üzerine yazar; ham veri değişmez.

Küme bazında ayrıntılı yorumlar: [FD001](EDA_FD001.md), [FD002](EDA_FD002.md),
[FD003](EDA_FD003.md), [FD004](EDA_FD004.md), [ortak karşılaştırma](EDA_KARSILASTIRMA.md).
