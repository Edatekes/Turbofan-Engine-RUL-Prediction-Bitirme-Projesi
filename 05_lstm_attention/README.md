# LSTM ve dikkat mekanizmaları

[Veri hazırlığından](../README.md) sonra bu klasörde çalışın. Örnek FD001 ve LSTM Flatten içindir.

```bash
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py preflight --out runs/fd001/lstm_flatten
python experiments/fd001/lstm_attention_163216/lstm_flatten/scripts/pipeline.py run --out runs/fd001/lstm_flatten
python scripts/lstm_attention/official_test.py --dataset fd001 --architecture lstm_flatten --training-dir runs/fd001/lstm_flatten --out runs/test/fd001/lstm_flatten
```

Diğer deneylerde tüm yollarda ve argümanlarda küme ile mimari adını birlikte güncelleyin. Kümeler `fd001`, `fd002`, `fd004`. Her kümede `lstm_flatten`, `lstm_self_attention_flatten`, `lstm_self_attention_pooling` ve `lstm_self_attention_last` ayrı eğitilir. [Sonuçlar](../GENEL_SONUCLAR.md).
