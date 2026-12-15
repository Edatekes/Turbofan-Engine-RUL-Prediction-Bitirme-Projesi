# LSTM Attention

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002, FD004
- Mimari adları lstm_flatten, lstm_self_attention_flatten, lstm_self_attention_last, lstm_self_attention_pooling

16, 32 ve 16 gizli birimli üç tek yönlü LSTM katmanı kullanılır. Öğrenme oranı ve epoch sayısı seçilmiş kayıttan alınır. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke lstm fd001 lstm_flatten
python run.py train lstm fd001 lstm_flatten
python run.py test lstm fd001 lstm_flatten
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
