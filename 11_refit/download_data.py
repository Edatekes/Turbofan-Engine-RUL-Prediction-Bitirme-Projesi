"""Doğrulanmış C-MAPSS arşivini indirir. Eğitim veya ön işleme yapmaz."""

import shutil
import tempfile
import urllib.request
from pathlib import Path

from shared import data_loader as loader

NASA = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"

DATA = loader.DEFAULT_DATA_DIR
ARCHIVE = DATA.parent / "CMAPSSData.zip"
MIRROR = "https://raw.githubusercontent.com/HugoReijm/PredictiveMaintenance/HEAD/data/raw/C-MAPSS/CMAPSSData.zip"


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
        for url in (NASA, loader.DATA_URL, MIRROR):
            print(f"İndiriliyor: {url}", flush=True)
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "RUL-research-project/1.0"}
                )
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
    raise RuntimeError(
        "İki kaynak da doğrulanamadı. Doğru CMAPSSData.zip dosyasını data/raw/ altına yerleştirin."
    )


def prepare():
    if DATA.is_symlink():
        raise ValueError("Ham veri klasörü sembolik bağ olamaz.")
    fetch()
    loader.download_dataset(DATA, loader.EXPECTED_FILES)
    for name in loader.EXPECTED_FILES:
        check(DATA / name, loader.FILE_SHA256[name])
    print("12 C-MAPSS dosyası doğrulandı.")


if __name__ == "__main__":
    prepare()
