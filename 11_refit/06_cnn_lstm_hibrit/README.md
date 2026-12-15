# Hibrit CNN–LSTM

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002
- Mimari adları paralel, paralel_cbam, paralel_frm, sirali

Gizli katman genişliği, öğrenme oranı, ağırlık cezası ve epoch sayısı seçilmiş kayıttan alınır. Adagrad kullanılır. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke hybrid fd001 sirali
python run.py train hybrid fd001 sirali
python run.py test hybrid fd001 sirali
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
