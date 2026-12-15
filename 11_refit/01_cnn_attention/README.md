# CNN Attention

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002, FD004
- Mimari adları cnn_flatten, cnn_self_attention_flatten, cnn_self_attention_last, cnn_self_attention_pooling

Öğrenme oranı ve refit epoch sayısı her mimari, kat ve seed için ayrı seçilmiştir. Üç nedensel evrişim katmanı ve AdamW kullanılır. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke cnn fd001 cnn_self_attention_last
python run.py train cnn fd001 cnn_self_attention_last
python run.py test cnn fd001 cnn_self_attention_last
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
