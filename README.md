# C-MAPSS ile kalan faydalı ömür tahmini

Bir uçak motorunun sensör geçmişinden kalan çalışma süresini çevrim cinsinden tahmin ediyoruz. Bağımsız modellerde her veri kümesi için ayrı eğitim yapılır. Sürekli öğrenmede aynı model FD001 → FD002 → FD003 → FD004 sırasıyla güncellenir.

**[Genel sonuçlar](GENEL_SONUCLAR.md)** · **[Sürekli öğrenmede ölçekleme karşılaştırması](sürekli_ögrenme2/02_resmi_test/reports/COMPARISON.md)** · **[Deneyleri çalıştırma](CALISTIRMA.md)**

Tabloları, grafikleri ve sonuç defterlerini incelemek için eğitim gerekmez. Depoda kaynak kodu, deney ayarları, motor bölmeleri ve seçilmiş sonuçlar bulunur. Ham veri, eğitilmiş modeller, ara kayıtlar ve model başına tahmin dosyaları yerelde oluşturulur. Sonuç tabloları tek başına tahmin üretmek için yeterli değildir.

## Çalıştırma seçenekleri

| Yöntem | Eğitim ve resmî test |
|---|---|
| [Tam eğitim](CALISTIRMA.md) | Hiperparametre aramasını ve model seçimini tekrarlayın, ardından modelleri eğitip resmî test verisiyle değerlendirin. |
| [Refit](11_refit/README.md) | Arama aşamasını atlayın. Her dış kat için önceden seçilmiş ayarlarla yeni bir model eğitip resmî test verisiyle değerlendirin. |

Sürekli öğrenme deneyleri yalnızca tam eğitim kapsamında çalıştırılır.

## Kurulum ve veriyi hazırlama

Komutları depo kökünden çalıştırın. CPU ortamı için 64 bit Python 3.12 kullanın. Windows 10/11 üzerinde WSL gerekmez. Uzun çıktı yolları için depoyu kısa bir dizine açın (örneğin `C:\RUL`).

**Windows PowerShell** ile kurulum ve kontrol

```powershell
$env:PYTHONUTF8 = "1"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 01_veri_yukleme/download_data.py
.\.venv\Scripts\python.exe -m pytest -q -rs
```

Devamındaki Bash komutları ve döngüleri için Windows'ta Git for Windows ile gelen Git Bash'i açın. PowerShell'de kurulum yaptıysanız her yeni Git Bash oturumunda mevcut ortamı etkinleştirin.

```bash
export PYTHONUTF8=1
source .venv/Scripts/activate
```

**Doğrudan Git Bash ile kurulum** için aşağıdaki bloğu kullanın. Linux'ta `py -3.12` yerine `python3.12`, etkinleştirme için `source .venv/bin/activate` kullanın.

```bash
export PYTHONUTF8=1
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python 01_veri_yukleme/download_data.py
```

[İndirme betiği](01_veri_yukleme/download_data.py) önce [NASA arşivini](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), erişim veya bütünlük sorunu olursa [Zenodo kopyasını](https://doi.org/10.5281/zenodo.15346912) dener. Arşiv ve 12 dosya SHA-256 ile denetlenir. Geçerli yerel arşiv yeniden indirilmez. Doğrulanamayan mevcut dosyanın üzerine yazılmaz.

Dört kümenin eğitim, test ve test hedef dosyaları `01_veri_yukleme/data/raw/CMAPSSData/` altına çıkarılır. FD001 hibrit paketlerinin beklediği yerel kopyalar da aynı arşivden hazırlanır. Bu dizinler Git kapsamı dışındadır.

```bash
cd 02_eda_ve_on_isleme
python src/rul_labels.py
python src/fd001_preprocessing.py
python scripts/fd002/prepare.py
python scripts/fd003_fd004/prepare.py --subset FD003
python scripts/fd003_fd004/prepare.py --subset FD004
cd ../03_model_girdisi
python dogrula.py
cd ..
```

## Deneyler ve ölçüm

| Bölüm | Kapsam |
|---|---|
| [Veri inceleme ve ön işleme](02_eda_ve_on_isleme/) · [Model girdileri](03_model_girdisi/) | Sensörler, motor bölmeleri, ölçekleme ve pencereleme |
| [CNN](04_cnn_attention/scripts/cnn_attention/README.md) | [FD001](04_cnn_attention/results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md) · [FD002](04_cnn_attention/results/fd002/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) · [FD004](04_cnn_attention/results/fd004/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) |
| [LSTM](05_lstm_attention/README.md) | [FD001](05_lstm_attention/results/fd001/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) · [FD002](05_lstm_attention/results/fd002/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) · [FD004](05_lstm_attention/results/fd004/lstm_attention_163216/OFFICIAL_TEST_REPORT.md) |
| [GRU](06_gru/README.md) | [FD001](06_gru/results/fd001/official_test/summary.csv) · [FD002](06_gru/results/fd002/official_test/summary.csv) · [FD004](06_gru/results/fd004/official_test/summary.csv) |
| [SVR](07_svr/results/COMPARISON.md) | [FD001](07_svr/results/fd001/official_test/summary.csv) · [FD002](07_svr/results/fd002/official_test/summary.csv) · [FD004](07_svr/results/fd004/official_test/summary.csv) |
| [Gradient Boosting](08_gradient_boosting/results/COMPARISON.md) | [FD001](08_gradient_boosting/results/fd001/official_test/summary.csv) · [FD002](08_gradient_boosting/results/fd002/official_test/summary.csv) · [FD004](08_gradient_boosting/results/fd004/official_test/summary.csv) |
| [CNN–LSTM](10_cnn_lstm_hibrit/) | [FD001](10_cnn_lstm_hibrit/fd001/REPORT.md) · [FD002](10_cnn_lstm_hibrit/fd002/COMPARISON.md) |
| [Sürekli öğrenme](09_surekli_ogrenme/03_resmi_test/reports/REPORT.md) | [Altı yöntem](09_surekli_ogrenme/02_birlesik_ve_oncelikli_replay/reports/SIX_METHOD_COMPARISON.md) ve sabit FD001 ölçekleyicileri |
| [Sürekli öğrenme 2](sürekli_ögrenme2/02_resmi_test/reports/REPORT.md) | [İlk üç yöntem](sürekli_ögrenme2/01_temel_yontemler/reports/REPORT.md), [göreve özgü sensör ölçekleme](sürekli_ögrenme2/02_resmi_test/reports/COMPARISON.md) ve sabit FD001 hedef ölçekleyicisi |

Her bölmede önce motorlar ayrılır. Dönüşümler ilgili eğitim motorlarından öğrenilir. Resmî test verisi ve hedefleri model seçimine girmez. Ana karşılaştırmada her test motorunun son gözlemi için RMSE ve MAE raporlanır. Daha düşük değer daha az hata anlamına gelir.

**Sürekli öğrenmeye başlamak için** FD001 üzerinde yalnızca [CNN Self-Attention Last eğitimini](04_cnn_attention/scripts/cnn_attention/README.md) bir kez tamamlayın. İki sürekli öğrenme deneyi de yerel ağırlıkları ve ölçekleyicileri aynı konumdan okur. Diğer modelleri eğitmek veya resmî testi çalıştırmak ön koşul değildir.

## Veri kaynağı ve lisans

C-MAPSS verisinin kaynağı [NASA Ames Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), A. Saxena ve K. Goebel (2008). [NASA kataloğunda](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) lisans belirtilmemiştir. [Zenodo kaydı](https://doi.org/10.5281/zenodo.15346912) [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansı taşır. Bu lisans proje koduna otomatik olarak uygulanmaz. [Atıf, veri kullanımı ve lisans ayrıntıları](DATA_LICENSE.md).
