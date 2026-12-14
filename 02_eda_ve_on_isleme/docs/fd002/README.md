# FD002 — bağımsız EDA ve nested-CV ön işleme

FD001 veya önceki FD002 keşif dosyaları değiştirilmez. Bu çalışma `src/fd002`, `scripts/fd002`, `tests/fd002`, `notebooks/fd002`, `results/fd002` ve `reports/fd002` altında ayrıdır. Ortak ham veri yükleyici yalnız dosya doğrulamak için yeniden kullanılır; FD001 modeli/sensör listesi/scaler/fold alınmaz.

## Onaylanan başlangıç protokolü

- FD002 eğitim:260motor; dış5-fold:208eğitim/52dış motor; iç3-fold:138/139eğitim ve70/69doğrulama motoru. DışKFold shuffle seed42, iç seed42+dışfold. Motor listeleri `results/fd002/preprocessing/folds.json` içindedir.
- Pencere40, eğitim/doğrulama/test kayan pencere adımı5; bitiş40,45,50,…; son çevrim zorla eklenmez. Motor içinde gerçek kronolojik sıra korunur. Koşula göre satırları ayırıp birleştirme **yoktur**.
- RUL cap125. Eğitimde RUL_raw=aynı motorun son çevrimi−çevrim. Resmî testte RUL_raw=resmî son RUL+son gözlenen çevrim−çevrim. Pencere hedefi son çevrimin min(RUL_raw,125) değeri. Etiket hesaplamak pencerelemeden önce yapılır; hedef olarak yalnız son etiket alınır.
- Sensörler şimdilik21kanal. ID,çevrim,koşul etiketi,operasyon ayarları ve RUL sensör girdisine eklenmez. Operasyon ayarları koşul tespiti için tutulur.
- Hedef standardizasyonu bu aşamada uygulanmaz; model isterse yalnız kendi eğitim motorlarına fit edilen ayrı bir hedef dönüşümü eklenebilir. FD001'in model ayarları varsayılmaz.

## 1. EDA

[EDA raporu](../../reports/fd002/eda.md) ve [çalıştırılmış notebook](../../notebooks/fd002/01_eda_and_preprocessing.ipynb).

Tamtrain üzerinde yalnız keşif için K-Means/iki normalizasyon fit edilir. Resmî test yalnız bu train-fit dönüşümlerle karşılaştırılır. EDA çıktıları ayrı `results/fd002/eda/` içindedir ve **model CV'sine girdi olmaz**. Test etiketleri EDA korelasyonlarında kullanılmaz.

Her motor uzunluğu; üç operasyon ayarı; altıkoşul sayıları; motor×koşul sayıları/oranları; ardışık geçişmatrisi ve motor bazlı geçişoranları; global ve koşul bazlı sensör varyansı/Pearson/Spearman; iki normalizasyon sonrası ilişkiler; train/test mesafeleri ve kısa test motorları kaydedilir.

## 2. Koşul belirleme

Yalnız ilgili eğitim motorlarının üç operasyon ayarına StandardScaler; ardından KMeans(k=6,n_init=10,seed42). Sensörler veya etiketler kümelemeye girmez. Doğrulama/dış/test için yalnız predict. Merkez etiketleri ham operasyon ayarı merkezlerinin leksikografik sırasıyla tanımlanır; fiziksel rejim isimleri değildir. Fold merkezleri/etiketleri yeniden öğrenilir, farklıfold sonuçları merkezleri kontrol etmeden fiziksel olarak eşit varsayılmaz.

## 3. İki ayrı normalizasyon

**condition_zscore:** Her koşul/sensör için o eğitim motorlarının bütün ilgili çevrimlerinden ortalama ve popülasyon standart sapması: `(x−mu_condition)/std_condition`.

**healthy_baseline:** Yalnız her eğitim motorunun **ilk20çevrimi** içinden koşula özel ortalama ve popülasyon standart sapması. Yalnız ortalama çıkarma değil, baseline z-score'dur. İlk20çevrimin tamamen sağlıklı olduğu kanıtlanmış değildir; bir erken-ömür varsayımıdır. Test motorunun kendi ilk20çevriminden istatistik öğrenilmez.

Her ikisinde çevrimler eşit ağırlıklıdır; uzun motorlar condition_zscore istatistiğine daha fazla satır verir. Bu, motor dengeli model kaybından ayrı bir seçimdir. Healthy-baseline motor başına toplam ilk20satırı kullanır; koşul sayıları farklı olabilir.

Koşul için5baseline satırından az varsa açık hata; doğrulama verisiyle tamamlama veya sessiz global fallback yok. Standart sapma<1e-8 olan sensör/koşulda ölçek1 kullanılır ve state'e işaretlenir. Böylece sıfıra bölme yoktur; yeni veri baseline'dan farklıysa fark tamamen gizlenmez.

**Model başlamadan yöntemi seçebilirsiniz.** İkisini modelle karşılaştırıp seçmek isterseniz yöntem de inner-CV adayının parçası olmalı. Dış motor veya resmî test skoruyla yöntem seçilip aynı skor tarafsız başarı diye sunulmamalı.

## 4. Sensör seçimi ve ablation

EDA'da koşul içinde sabit görünen1,5,18,19sensörleri çıkarılma adaylarıdır; otomatik çıkarılmadı. Veriyle öğrendiğimiz bir sensör filtresi yalnız inner-training motorlarında yeniden hesaplanmalıdır. Global EDA kararına dayanan sabit bir liste kullanılırsa CV'nin sensör seçimi dahil tamamen bağımsız olmadığı açıkça belirtilmelidir.

Global/koşul varyansı, ham/cap125 Pearson ve Spearman, normalizasyon sonrası korelasyonlar EDA CSV'lerindedir. Ek motor-içi koşul merkezleme kontrolü de vardır. Herfold için koşul içinde sabit adaylar `sensor_candidate_stability.csv` içine yazılır. Düşük korelasyon otomatik yararsız sensör anlamına gelmez; sensörler arası etkileşim olabilir. Koşul içi pozitif doğrusal ölçekleme o koşulun korelasyonunu değiştirmez; global korelasyon değişebilir.

**Sensor ablation için model gerekir.** Plan: aynı inner motorlar/tohum/bütçe ile tüm sensörler ve sensör çıkarılmış varyantlar eğitilir; inner doğrulamayla karar verilir; seçilen listeyle208motorda yeniden fit ve52dış motorda değerlendirme yapılır. Bu hazırlıkta model veya ablation performansı üretilmedi. `prepare_split(..., sensors=[...])` önceden belirlenmiş sensör listesiyle veri üretir; veriyle seçilen liste için yalnız o inner-training altkümesini kullanmak gerekir.

## 5–6. Pencereler ve etiketler

1. Motor bazlı ayrımı yap.
2. Yalnız eğitim motorlarıyla koşul modeli ve seçilen normalizasyonu fit et.
3. Her çevrimin koşulunu tahmin et, o koşulun eğitim istatistiğiyle normalize et.
4. Her motorun kronolojik dizisinden40ardışık çevrimi al. Pencere birden fazla koşul içerebilir.
5. Son çevrimin RUL125etiketini hedef al.

Hiçbir test/doğrulama örneğinin istatistiği fit'e katılmaz. Aynı motor hem eğitim hem doğrulama tarafına gelemez. Motor ömrü ve etiketi girdilerde bulunmaz. Normalize edilmiş tek global dosya üretip sonra CV'ye bölme yapılmaz.

## Kısa test motorları ve resmi değerlendirme

12testmotoru40çevrimden kısadır:28,51,59,83,101,122,165,201,205,218,223,249. Şimdilik yapay satır veya padding yok; bunlar açık listede döner. Tüm259motor üzerinde resmî son-nokta skoru istenirse bu12motor için model aşamasında maskeli padding, kısa-pencere uyumlu mimari veya ayrı önceden tanımlı politika gerekir. Yalnız247motorun skorunu tamFD002testskoru diye sunamayız.

`windows(..., endpoint_only=True)` her yeterli geçmişi olan motorun **son gözlenen çevriminde** bir pencere üretir; stride5ızgarasına denk gelmese de son pencereyi kullanır. Bu, bütün-pencere CV değerlendirmesinden ayrı bir rapordur. Kullanıcının stride5kuralı normal kayan pencere modunda uygulanır; resmî son-nokta protokolü ayrıca açıkça seçilir.

## Model kodunda kullanım

```python
from fd002.pipeline import load_fd002, make_folds, prepare_split
train = load_fd002()
inner = make_folds(train)['folds'][0]['inner_folds'][0]
processor, training, validation = prepare_split(
    train,
    inner['training_engines'], inner['validation_engines'],
    method='healthy_baseline',  # veya 'condition_zscore'
)
X_train, train_meta, short_train = training
X_valid, valid_meta, short_valid = validation
y_train = train_meta['target'].to_numpy()
# Model motor dengeli kayıp isterse ağırlıkları train_meta.unit_number'dan hesaplar.
```

Herinner ayrımda fonksiyon yeniden çağrılır. Dışrefit için kendi208motoruyla yeni işlemci/model fit edilir;52motor yalnız değerlendirilir. Bütüntrain ile finalfit ancak model/yöntem seçimi tamamlandıktan sonra yapılır. Resmî testte `load_fd002('test', labels=False)` ve seçilmiş finalprocessor.transform kullanılır; fit çağrılmaz.

## Yeniden üretim

Depo kökünden:

```bash
.venv/bin/python scripts/fd002/eda.py
.venv/bin/python scripts/fd002/prepare.py
.venv/bin/python -m pytest -q tests/fd002
```

Bağımlılıklar `requirements-eda.txt` içindedir. Ham dosyalar Git dışında kalır; ortak yükleyici mevcut doğrulanmış arşivden veya sabit SHA256'lı arşivden yükler. Üretilen rapor/CSV/grafik/fold/state Git'tedir. Büyük pencere tensörleri gerektikçe `prepare_split` ile oluşturulur; CSV indeksleri ve SHA256 kayıtları saklanır.

Model eğitimi yapılmadı; iki yöntem için15inner+5outer-refit olmak üzere40ayrı ön işlemci fit edildi. Her pencere normalize edilmiş kronolojik ham diziyle birebir karşılaştırılır. JSON'dan işlemci yeniden yüklenip doğrulama dönüşümünün birebir aynı olduğu kontrol edilir.

## Tamamlanan kontroller

40ön işlemci ve bütün pencere indeksleri doğrulandı. Yedi test geçti; notebook'un7kod hücresi hatasız çalıştırıldı. Herfitte koşul içinde sabit adaylar1,5,18,19olarak aynı kaldı. En küçük koşul-baseline örnekleminde383satır bulundu; yetersiz-baseline fallback kullanılmadı. Eğitimde toplam8.818stride5pencere, resmî testte4.895stride5pencere vardır. Resmî son-nokta modunda247motor uygundur; diğer12motor için kısa-geçmiş politikası henüz seçilmemiştir.
