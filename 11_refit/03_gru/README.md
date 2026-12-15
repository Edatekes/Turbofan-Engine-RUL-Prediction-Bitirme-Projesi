# GRU

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002, FD004
- Mimari adları gru

Gizli katman genişliği, dropout, ağırlık cezası ve epoch sayısı kayıttan alınır. AdamW ve 125 ile ölçeklenen hedef kullanılır. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke gru fd001 gru
python run.py train gru fd001 gru
python run.py test gru fd001 gru
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
