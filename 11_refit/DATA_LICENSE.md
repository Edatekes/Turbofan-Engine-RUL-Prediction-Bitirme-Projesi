# C-MAPSS veri kaynağı ve atıf

A. Saxena and K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*. NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. [NASA PCoE veri deposu, veri seti 6](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

Simülasyonun akademik kaynağı A. Saxena, K. Goebel, D. Simon ve N. Eklund (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. International Conference on Prognostics and Health Management. [DOI 10.1109/PHM.2008.4711414](https://doi.org/10.1109/PHM.2008.4711414).

## Dağıtım ve kullanım

- [NASA katalog kaydı](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) lisans belirtmez. [Birincil indirme](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) NASA sunucusundadır.
- [Zenodo, DOI 10.5281/zenodo.15346912](https://zenodo.org/records/15346912) yedek kayıttır. Bu kayıtta belirtilen [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) kapsamında yeniden kullanımda kaynağa atıf yapın, lisansa bağlantı verin ve değişiklikleri belirtin.
- Kaynak arşiv ve ham ölçüm dosyaları depoda dağıtılmaz. İndirme sırasında kaynak içerik değiştirilmez. Analizlerde motor bazında bölme, sensör seçimi, ölçekleme, 40 çevrimlik pencereleme ve 125 çevrimlik hedef sınırı uygulanır. Depodaki grafikler, tablolar ve model sonuçları bu çalışmada üretilmiştir.
- Veri kaydındaki lisans yazılım için ayrıca bir lisans vermez. Bu belge proje koduna lisans atamaz.

Doğrulanan `CMAPSSData.zip` SHA-256 değeri `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`. [Dosya bazında özetler](shared/cmapss_checksums.json).

İlk iki kaynağa erişilemediğinde [üçüncü arşiv kopyası](https://github.com/HugoReijm/PredictiveMaintenance/tree/HEAD/data/raw/C-MAPSS) denenir. İndirilen arşiv yalnızca yukarıdaki SHA-256 değeriyle eşleşirse kullanılır.
