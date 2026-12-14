# FD002 — ayrı EDA ve koşul analizi



Eğitim: **53,759 satır / 260 motor**. Resmî test: **33,991 satır / 259 motor**.

Eğitimde tam ömür aralığı 128–378 çevrim. Test uzunlukları kesilmiş gözlem geçmişidir; toplam ömür değildir.

40 çevrimden kısa test motorları: **[28, 51, 59, 83, 101, 122, 165, 201, 205, 218, 223, 249]**, toplam 12. Tam40pencere için bunlara ayrıca politika gerekir; sessizce tam test skoru iddia edilmez.



## Koşullar

K-Means yalnız üç operasyon ayarında, train-fit StandardScaler sonrası k=6,n_init=10,seed42. Train örneklem silhouette=0.9972. Sensör/RUL kümeleme girdisi değil.

Koşul numaraları centroid sırasından türetilen etiketlerdir; fiziksel rejim ismi değildir. Yeni foldlarda model yeniden öğrenilir. Merkezler ve kayıt adetleri CSV olarak saklanır.

Motor başına ortalama ardışık koşul değişim oranı train=0.825, test=0.823. Geçişler motor sınırını aşmaz.



## Sensörler ve normalizasyon

Bütün koşulların kendi içinde sabit sensör adayları: ['sensor_1', 'sensor_5', 'sensor_18', 'sensor_19']. Bu EDA otomatik sensör elemesi değildir; FD001 listesi taşınmaz.

Global/koşul bazlı varyans; Pearson/Spearman; ham ve125tavanlı RUL ilişkileri; iki normalizasyon sonrası ilişkiler dosyalardadır. Sabit veya standart sapması1e-8altındaki sayısal-sabit sensörde korelasyon NaN bırakılır; kayan nokta artıklarına korelasyon anlamı yüklenmez.

Koşul içi pozitif doğrusal z-dönüşümü o koşulun Pearson/Spearman korelasyonunu değiştirmez. Esas değişim koşullar birlikte değerlendirildiğinde görülür. Normalizasyon sonrası artan global korelasyon yeni bağımsız başarı kanıtı değildir.

Healthy-baseline: her eğitim motorunun ilk20çevriminden, her koşula özel ortalama ve standart sapma. Erken ömür referansıdır; doğrulanmış sağlıklı etiket değildir. Standart sapma<1e-8 ise ölçek1 kullanılır ve işaretlenir.



## Train/test farkı ve sızıntı sınırı

Test yalnız train-fit koşul/normalizasyonla dönüştürüldü. K-Means, scaler ve baseline teste fit edilmedi; test RUL etiketi bu EDA içinde okunmadı.

Koşul oranı, KS istatistiği, Wasserstein mesafesi ve standartlaştırılmış ortalama farkı betimseldir. Çevrimler bağımsız örnek değildir; KS p-değeriyle anlamlılık iddia edilmez. Kesilmiş test geçmişi yaş/RUL karışımını değiştirir; her fark yeni çalışma rejimi değildir.

Train merkezlerine uzaklık için train%99,9 eşiğini aşan test satırı: 37; bu otomatik anomali etiketi değildir.

Bütün train üzerindeki EDA fitleri yalnız görselleştirme içindir. Model tarafında ayrı inner-training fitleri kullanılır. Test grafiklerine bakarak sensör/normalizasyon ayarı seçilmemeli.



## Sonraki kararlar

21 sensör korunur; sabit adaylar ve korelasyonlar incelenir. Öğrenilmiş sensör seçimi yalnız inner-training motorları üzerinden yapılır. Sensor ablation model gerektirir; bu aşamada tamamlandığı iddia edilmez.

İki normalizasyon ayrı seçenek olarak hazırdır. Birini önceden seçebilirsiniz; sonuçla seçim yapılacaksa inner CV adayı olmalıdır. Dış fold veya resmî testle yöntem seçilmez.



![01_engine_lengths](../../results/fd002/eda/01_engine_lengths.png)



![02_operating_settings](../../results/fd002/eda/02_operating_settings.png)



![03_conditions](../../results/fd002/eda/03_conditions.png)



![04_transitions](../../results/fd002/eda/04_transitions.png)



![05_sensor_variances](../../results/fd002/eda/05_sensor_variances.png)



![06_spearman_correlations](../../results/fd002/eda/06_spearman_correlations.png)



![07_before_after_engine1](../../results/fd002/eda/07_before_after_engine1.png)



![08_train_test_normalized](../../results/fd002/eda/08_train_test_normalized.png)
