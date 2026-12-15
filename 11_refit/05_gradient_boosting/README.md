# Gradient Boosting

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002, FD004
- Mimari adları gradient_boosting

Ağaç sayısı, öğrenme oranı, azami derinlik ve yaprak başına en az örnek sayısı kayıttan alınır. FD001 ham pencereleri kullanır. FD002 ve FD004 koşul bazlı ölçekleme kullanır. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke gb fd001 gradient_boosting
python run.py train gb fd001 gradient_boosting
python run.py test gb fd001 gradient_boosting
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
