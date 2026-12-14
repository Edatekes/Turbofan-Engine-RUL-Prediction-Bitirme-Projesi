"""Doğrulanmış C-MAPSS arşivini indirir. Eğitim veya ön işleme yapmaz."""
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from cmapss import loader

NASA = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
ROOT = Path(__file__).resolve().parents[1]
DATA = loader.DEFAULT_DATA_DIR
ARCHIVE = DATA.parent / "CMAPSSData.zip"
README_HASH = "4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b"


def check(path, expected):
    if path.is_symlink() or not path.is_file() or loader.file_digest(path) != expected:
        raise ValueError(f"Dosya doğrulanamadı. Üzerine yazılmadı: {path}")


def fetch():
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() or ARCHIVE.is_symlink():
        check(ARCHIVE, loader.ARCHIVE_SHA256)
        return
    with tempfile.TemporaryDirectory(dir=DATA.parent) as temp:
        partial = Path(temp) / "CMAPSSData.zip"
        for url in (NASA, loader.DATA_URL):
            print(f"İndiriliyor: {url}", flush=True)
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "RUL-research-project/1.0"})
                with urllib.request.urlopen(request, timeout=90) as src, partial.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                check(partial, loader.ARCHIVE_SHA256)
            except (OSError, ValueError) as error:
                print(f"Kaynak kullanılamadı: {error}")
                continue
            if ARCHIVE.exists():
                check(ARCHIVE, loader.ARCHIVE_SHA256)
            else:
                partial.replace(ARCHIVE)
            return
    raise RuntimeError("İki kaynak da doğrulanamadı. Doğru CMAPSSData.zip dosyasını 01_veri_yukleme/data/raw/ altına yerleştirin.")


def prepare():
    if DATA.is_symlink():
        raise ValueError("Ham veri klasörü sembolik bağ olamaz.")
    fetch()
    loader.download_dataset(DATA, loader.EXPECTED_FILES)
    for name in loader.EXPECTED_FILES:
        check(DATA / name, loader.FILE_SHA256[name])
    # FD001 paketlerinin kaynak kodu ve bütünlük denetimi yerel data/ bekler.
    hybrid = ROOT / "10_cnn_lstm_hibrit" / "fd001"
    with tempfile.TemporaryDirectory(dir=DATA.parent) as temp:
        readme = Path(temp) / "readme.txt"
        with zipfile.ZipFile(ARCHIVE) as archive:
            readme.write_bytes(archive.read("readme.txt"))
        check(readme, README_HASH)
        for package in sorted(hybrid.glob("0*")):
            dest = package / "data"
            if dest.is_symlink():
                raise ValueError(f"Geçersiz veri bağlantısı: {dest}")
            dest.mkdir(exist_ok=True)
            for src in [readme, *(DATA / n for n in loader.EXPECTED_FILES if n.endswith("_FD001.txt"))]:
                expected = README_HASH if src == readme else loader.FILE_SHA256[src.name]
                target = dest / src.name
                if not target.exists() and not target.is_symlink():
                    with src.open("rb") as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
                check(target, expected)
    print("12 kaynak dosya ve FD001 hibrit girdileri doğrulandı.")


if __name__ == "__main__":
    prepare()
