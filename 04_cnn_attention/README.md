# CNN ve dikkat mekanizmaları

Her veri kümesinde dört mimari karşılaştırılır. Temel CNN çıktısı düzleştirilir. Self-attention kullanan üç modelde ise düzleştirme, havuzlama veya son zaman adımı kullanılır.

## Deneyler ve hazır sonuçlar

| Küme | Deney kodu | Dış doğrulama | Resmî test |
| --- | --- | --- | --- |
| FD001 | [Çalıştırma betiği](scripts/fd001/attention_experiment.py) · [Deneyler](experiments/fd001/) | [Dört mimari](reports/fd001/cnn_attention_comparison.md) | [Test raporu](results/fd001/cnn_attention_comparison/official_test/OFFICIAL_TEST_REPORT.md) |
| FD002 | [Çalıştırma betiği](scripts/fd002/attention_experiment.py) · [Deneyler](experiments/fd002/) | [Dört mimari](reports/fd002/cnn_attention_4model.md) | [Test raporu](results/fd002/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) |
| FD004 | [Çalıştırma betiği](scripts/fd004/attention_experiment.py) · [Deneyler](experiments/fd004/) | [Dört mimari](reports/fd004/cnn_attention_4model.md) | [Test raporu](results/fd004/cnn_attention_4model/official_test/OFFICIAL_TEST_REPORT.md) |

[Üç kümenin resmî test karşılaştırması](reports/cnn_attention_official_tests.md)

## Yerel çalıştırma

[Veriyi hazırlayın](../README.md#kurulum-ve-veriyi-hazırlama). [FD001 deney kılavuzu](docs/fd001/CNN_ATTENTION_EXPERIMENTS.md) dört mimariyi açıklar. Sürekli öğrenmeye geçecekseniz [FD001 başlangıç modeli ve kayıt kontrolü](scripts/cnn_attention/README.md) adımlarını izleyin.
