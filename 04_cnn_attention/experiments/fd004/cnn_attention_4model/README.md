# FD004 — dört CNN okuma yöntemi

Kaynaklar eğitimde kullanılan halleriyle korunur. Orijinal package_manifest.json kaynak paket kimliğidir; Colab notebook'u, yükleme hücreleri ve yinelenen hamveri taşınmadığından manifestteki her dosyanın bu arşivde bulunduğu iddia edilmez. Depo giriş betiği ilgili kaynak/config dosyalarını ve ortak hamveriyi doğrular.

04_cnn_attention klasöründe:
```bash
python scripts/fd004/attention_experiment.py check --experiment cnn_attention_4model
python scripts/fd004/attention_experiment.py verify --experiment cnn_attention_4model
```
Yeni eğitim için farklı çıktı dizini kullanın:
```bash
python scripts/fd004/attention_experiment.py preflight --experiment cnn_attention_4model --out data/runs/fd004_cnn4
python scripts/fd004/attention_experiment.py run --experiment cnn_attention_4model --out data/runs/fd004_cnn4
```
Model, kayıp, erken durdurma ve seçim kodu değişmeden çalışır. Hamveri, ortak ../01_veri_yukleme/data/raw/CMAPSSData/train_FD004.txt yolundan alınır. Dış skora göre yeniden seçim yapılmaz. Nihai rapor reports/fd004/cnn_attention_4model.md yolundadır.

İç eğitim gruplarını iki süreçte yürütmek için önce yukarıdaki `preflight` komutuna `--out runs/fd004_cnn4` verin. Ardından `python experiments/fd004/cnn_attention_4model/provenance/parallel_execution.py` çalıştırın.
