# SVR

[Kurulum ve çıktı düzeni](../README.md)

- Veri kümeleri FD001, FD002, FD004
- Mimari adları svr

RBF çekirdeği için C ve epsilon kat başına seçilmiştir. FD001 pencereleri StandardScaler ile ölçeklenir. FD002 ve FD004 için koşul bazlı ölçeklenmiş pencereler doğrudan SVR girdisidir. Pencere uzunluğu 40 çevrimdir. Her dış katın parametreleri [seçim dosyalarında](selected_parameters/), motor bölmeleri [ayar dosyalarında](config/) yer alır.

Komutları bu klasörün bir üstünde, run.py dosyasının bulunduğu dizinde çalıştırın.

```bash
python run.py smoke svr fd001 svr
python run.py train svr fd001 svr
python run.py test svr fd001 svr
```

Kısa kontrolün ardından train komutu yeni model eğitir. Test komutu yalnızca tam bütçeli eğitim kayıtlarını okur.
