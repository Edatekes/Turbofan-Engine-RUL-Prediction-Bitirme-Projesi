# Seçilmiş hiperparametrelerle yeniden eğitim

Bu klasör tek başına taşınabilir. Python bağımlılıkları kurulduktan ve C-MAPSS verisi hazırlandıktan sonra eğitim ve test çevrimdışı çalışır. Eğitilmiş ağırlık gerekmez. Tüm dosya yolları bu klasöre göre hesaplanır.

Her deney, daha önce iç doğrulamada seçilmiş ayarlarla **dış katın eğitim motorlarında yeni bir model** eğitir. Hiperparametre araması ve epoch seçimi tekrarlanmaz. Beş dış katın her biri kendi eğitim motorlarını ve kendi ölçekleyicisini kullanır. Tüm motorları birleştirerek tek model eğitilmez. Sürekli öğrenme deneyleri kapsam dışındadır.

## Seçilmiş hiperparametreler

| Model kılavuzu | FD001 | FD002 | FD004 |
| --- | --- | --- | --- |
| [CNN](01_cnn_attention/README.md) | [FD001](01_cnn_attention/selected_parameters/fd001/) | [FD002](01_cnn_attention/selected_parameters/fd002/) | [FD004](01_cnn_attention/selected_parameters/fd004/) |
| [LSTM](02_lstm_attention/README.md) | [FD001](02_lstm_attention/selected_parameters/fd001/) | [FD002](02_lstm_attention/selected_parameters/fd002/) | [FD004](02_lstm_attention/selected_parameters/fd004/) |
| [GRU](03_gru/README.md) | [FD001](03_gru/selected_parameters/fd001/) | [FD002](03_gru/selected_parameters/fd002/) | [FD004](03_gru/selected_parameters/fd004/) |
| [SVR](04_svr/README.md) | [FD001](04_svr/selected_parameters/fd001/) | [FD002](04_svr/selected_parameters/fd002/) | [FD004](04_svr/selected_parameters/fd004/) |
| [Gradient Boosting](05_gradient_boosting/README.md) | [FD001](05_gradient_boosting/selected_parameters/fd001/) | [FD002](05_gradient_boosting/selected_parameters/fd002/) | [FD004](05_gradient_boosting/selected_parameters/fd004/) |
| [CNN–LSTM](06_cnn_lstm_hibrit/README.md) | [FD001](06_cnn_lstm_hibrit/selected_parameters/fd001/) | [FD002](06_cnn_lstm_hibrit/selected_parameters/fd002/) | Kapsam dışı |

## Kurulum

Komutları bu README'nin bulunduğu dizinde, 64 bit Python 3.12 ile çalıştırın. Windows'ta kısa bir klasör yolu kullanın. CPU kurulumu için Linux veya Windows x86-64 önerilir.

Linux / Bash

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows / PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Sonraki komutlar her iki ortamda aynıdır. Doğrulama kontrollerinin etkin kalması için Python'u optimizasyon bayrağı olmadan çalıştırın.

```bash
python run.py verify
python download_data.py
python run.py list
python run.py smoke cnn fd001 cnn_self_attention_last
```

`verify` çevrimdışı çalışır. Dosya bütünlüğü, motor bölmeleri, 905 seçim kaydı ve varsa epoch medyanlarını kontrol eder. `list` her deneyin komut argümanlarını ve kayıt sayısını gösterir. Son sütundaki sayıyı komuta eklemeyin.

Betik önce NASA’yı, gerekirse Zenodo’yu dener. Betik arşivin ve 12 ham dosyanın SHA-256 değerlerini doğrular. İki kaynağa da erişilemiyorsa [doğru arşivi](DATA_LICENSE.md) açmadan `data/raw/CMAPSSData.zip` konumuna koyup aynı komutu çalıştırın. Her model gerekli ön işlemeyi kendisi yapar. Eğitimde yalnızca ilgili eğitim motorlarının verisiyle ölçekleme öğrenilir.

## Model seçimi

| Aile | Komut adı | Veri kümeleri | Mimari sayısı | Kayıt |
|---|---|---|---:|---:|
| [CNN](01_cnn_attention/README.md) | cnn | FD001, FD002, FD004 | 4 | 300 |
| [LSTM](02_lstm_attention/README.md) | lstm | FD001, FD002, FD004 | 4 | 300 |
| [GRU](03_gru/README.md) | gru | FD001, FD002, FD004 | 1 | 75 |
| [SVR](04_svr/README.md) | svr | FD001, FD002, FD004 | 1 | 15 |
| [Gradient Boosting](05_gradient_boosting/README.md) | gb | FD001, FD002, FD004 | 1 | 15 |
| [CNN–LSTM](06_cnn_lstm_hibrit/README.md) | hybrid | FD001, FD002 | 4 | 200 |

Bir mimari ve veri kümesi için örnek kullanım

```bash
python run.py train cnn fd001 cnn_self_attention_last
python run.py test cnn fd001 cnn_self_attention_last
```

`train` yalnızca eğitir. `test` ilgili yerel ağırlıkları ve ölçekleyicileri kontrol edip test tahminlerini üretir. Eksik eğitim varsa durur. `all` seçtiğiniz tek deney için bu iki adımı sırayla uygular.

```bash
python run.py all gru fd002
python run.py all hybrid fd001 paralel_cbam --fold 3 --seed 307
python run.py all svr fd001 --fold 1
```

- Filtre yoksa beş dış katın tamamı, sinir ağlarında her kat için beş seed (101, 211, 307, 1001, 2030) çalışır. `--fold` 1 ile 5 arasındadır. SVR ve Gradient Boosting için `--seed` kullanılmaz.
- `smoke` varsayılan olarak birinci katı ve varsa 101 seed'ini kullanır. Ağlar bir epoch eğitilir. Klasik modellerde her 40 eğitim penceresinden biri kullanılır. Bu mod çalışabilirlik kontrolüdür. Skorlarını deney sonuçları olarak raporlamayın.
- Tekrar çalıştırıldığında kimliği ve dosya özetleri doğrulanan tamamlanmış modeller yeniden kullanılır. Kesilen model baştan eğitilir. Eğitimleri yeniden sıfırdan yapmak için boş bir çalışma kopyası kullanın.
- Yalnızca güvenilir yerel model dosyalarını yükleyin. Bu sürüm, önceki sürümde aynı eğitim kodu ve parametrelerle tamamlanmış kayıtları da tanır. Bilinmeyen paket kimlikleri reddedilir.

## Çalışma kilidi ve sonuçların korunması

Aynı aile, veri kümesi, mimari ve çalışma modu için aynı anda tek komut çalışır. Farklı fold veya seed seçmek bu kilidi ayırmaz. Farklı mimariler ve `smoke` ile `full` birbirinden bağımsızdır. Windows ve Linux süreç kapandığında kilidi bırakır. Diskte kalan `.writer.lock` dosyasını silmeyin.

`test` önce seçilen tüm kayıtları kontrol eder. Eksik veya bozuk kayıt varsa yeni test sonucu yazmaz. Tek bir kaydı sınamak için `--fold` ve gerekiyorsa `--seed` belirtin. `all` eksik modelleri tamamlar ve her modeli doğrular. Resmî testler tüm seçili modeller hazır olduğunda başlar. Bozuk bir eğitim kaydının üzerine otomatik olarak yazılmaz.

Tahminler, metrikler ve özetler önce geçici dizinde oluşturulur. Yazma hatasında önceki dosyalar geri yüklenir. Dosyalar değiştirilirken işlem zorla kapatılırsa aynı deneyin bir sonraki komutu yarım kalan değişiklikleri geri alır. Bu durumda `.publication.json` ve `.stage-*` dizinlerini koruyun. Excel gibi bir uygulama dosyayı açık tutuyorsa kapatın ve aynı komutu tekrarlayın. Özetleri komut başarıyla tamamlandıktan sonra okuyun.

Veri veya eğitim gerektirmeyen kontrolleri bu klasörde çalıştırabilirsiniz.

```bash
python run.py verify
python -m unittest -v test_preflight test_run_safety
```

## Çıktılar ve değerlendirme

Tam bütçeli koşular `runs/full/<aile>/<veri>/<mimari>/`, kısa kontroller `runs/smoke/` altındadır. Her katın `seed_*` veya `model` klasöründe model, eğitim kaydı ve test çalıştırıldığında `official_test/predictions.csv.gz` ile `metrics.json` bulunur. Tam deneyin toplu tablosu `official_test/summary.csv`, filtrelenmiş koşuların tablosu `partial/` altındadır. Filtreli eğitimleri tamamladıktan sonra filtresiz `test` komutuyla toplu rapor üretilebilir.

`official_last` her motorun gözlenen son çevrimini, `stride5` deneyin özgün beş çevrim aralıklı değerlendirmesini kullanır. Hedef üst sınırı 125 çevrimdir. Ağlarda kat skorları önce seed başına ortalanır. Klasik modellerde kat skorları doğrudan özetlenir. Standart sapma için en az iki gözlem gerekir. Bu skorlar model tahminlerini birleştiren bir ensemble skoru değildir.

## Tekrarlanabilirlik kontrolleri

```bash
python check_refit.py --smoke
python check_refit.py --reference
```

İlk komut 41 mimari ve veri kümesi birleşimini kısa modda sınar. İkincisi her aile için bir seçilmiş katı tam refit bütçesiyle çalıştırır ve iki test kapsamındaki RMSE ile MAE değerlerini `reference_scores.json` ile karşılaştırır. Her ikisi de daha önce doğrulanmış tamamlanmış modelleri kullanabilir. Referans skorları yalnızca bu karşılaştırmada okunur. Farklı işlemci ve kütüphane sürümlerinde sayısal farklar oluşabilir. Mutlak tolerans 0,00001 ve bağıl tolerans 0,000001'dir.

`selected_parameters/` altındaki kayıtlar seçim aşamasının sabit çıktılarıdır. `config/` motor bölmelerini, `src/` model ve hesaplama kodlarını, `scripts/` çalıştırma girişlerini içerir. Ortak işlevler bu paket içindeki `shared/` dizinindedir. Kaynak ve seçim sürümlerinin kimlikleri ile dosya özetleri `manifest.json` içindedir. Seçimlerin bağımsız olarak yeniden yapılması bu deneyin kapsamı dışındadır.
