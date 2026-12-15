# 2. Veriyi tanıma, EDA ve ön işleme

**FD002 ayrıntılı notebook’unu çalıştırmadan önce** [ham veriyi indirin](../README.md#kurulum-ve-veriyi-hazırlama). Ardından `02_eda_ve_on_isleme` klasöründe sırasıyla `python scripts/fd002/eda.py` ve `python scripts/fd002/prepare.py` komutlarını çalıştırın. İkinci komut tamamlanınca [notebook’u](notebooks/fd002/01_eda_and_preprocessing.ipynb) baştan çalıştırabilirsiniz. Kayıtlı grafik ve tabloları incelemek için bu adımlar gerekmez.

## İnceleme sırası

1. **Veri kalitesi ve ömürler.** Dört eğitim kümesi aynı kodla incelenir. Satır ve motor sayıları, eksik değerler, çevrim sürekliliği, motor ömürleri, sabit sensörler ve sensör yörüngeleri çıkarılır. [Ortak EDA kodu](src/cmapss_eda.py)
2. **Koşullar ve sensör ilişkileri.** Motor içi ve koşul içi korelasyonlar, erken/geç dönem çiftleri ve farklı RUL tavanlarının dağılıma etkisi incelenir. Aşağıdaki bağlantılar her kümenin çalıştırılmış notebook'una ve çıktılarına gider.
3. **Kümeler arası karşılaştırma.** Aynı ölçümler dört küme için bir araya getirilir. [Karşılaştırma notebook'u](notebooks/05_eda_comparison.ipynb) · [Tablolar ve grafikler](results/eda_comparison/)
4. **Etiket ve ön işleme.** Eğitim hedefi her motorun son çevriminden mevcut çevrimin çıkarılmasıyla bulunur. FD001 için 14 seçilmiş sensörü özgün değerleriyle içeren tablo saklanır. FD002–FD004 için bölme listeleri, motorlara özel dönüşümler ve pencere indeksleri bulunur. [Çevrim etiketleri ve FD001 tablosu](data/processed/) · [Statik model girdileri](../03_model_girdisi/)

| Küme | Eğitim verisini tanıma | Küme ayrıntısı | Ön işleme kayıtları |
|---|---|---|---|
| FD001 | [Notebook](notebooks/01_eda_cmapss.ipynb) · [Grafik ve tablolar](results/eda_fd001/) | [14 sensörün seçimi](docs/ADIM_03_FD001_ONISLEME.md) | [Motor bölmeleri](results/fd001_folds.json) |
| FD002 | [Notebook](notebooks/02_eda_fd002.ipynb) · [Grafik ve tablolar](results/eda_fd002/) | [Koşullar ve dağılımlar](notebooks/fd002/01_eda_and_preprocessing.ipynb) · [Ayrıntılı EDA](results/fd002/eda/) | [Koşul bazlı ve ilk 20 çevrim referanslı dönüşümler](results/fd002/preprocessing/) |
| FD003 | [Notebook](notebooks/03_eda_fd003.ipynb) · [Grafik ve tablolar](results/eda_fd003/) | [Ayrıntılı notebook](notebooks/fd003/01_eda_preprocessing.ipynb) · [Ayrıntılı EDA](results/fd003/eda/) | [Tek koşullu standardizasyon](results/fd003/preprocessing/) |
| FD004 | [Notebook](notebooks/04_eda_fd004.ipynb) · [Grafik ve tablolar](results/eda_fd004/) | [Ayrıntılı notebook](notebooks/fd004/01_eda_preprocessing.ipynb) · [Ayrıntılı EDA](results/fd004/eda/) | [Koşul bazlı ve ilk 20 çevrim referanslı dönüşümler](results/fd004/preprocessing/) |

İlk dört notebook yalnız eğitim kümesini kullanır. Küme ayrıntılarındaki train/test dağılım grafikleri betimleyicidir. `EDA_ONLY` ön ekli dönüşümler EDA içindir. Model kodu kendi fold'una ait ön işleme kaydını kullanır. Veri yolları [veri yükleme](../01_veri_yukleme/), sensör profilleri [model girdileri](../03_model_girdisi/) bölümünde açıklanır.

## Yeniden üretim

Bu klasörde aşağıdaki komutlar çalıştırılabilir. Mevcut grafik ve tablolar doğrudan incelenebilir.

```sh
python src/rul_labels.py
python src/cmapss_eda.py --subset all
python src/fd001_preprocessing.py
python scripts/fd002/eda.py
python scripts/fd002/prepare.py
python scripts/fd003_fd004/eda.py --subset FD003
python scripts/fd003_fd004/prepare.py --subset FD003
python scripts/fd003_fd004/report.py --subset FD003
python scripts/fd003_fd004/eda.py --subset FD004
python scripts/fd003_fd004/prepare.py --subset FD004
python scripts/fd003_fd004/report.py --subset FD004
python -m pytest -q tests
```
