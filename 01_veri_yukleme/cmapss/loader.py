"""Load verified C-MAPSS raw data. Defaults to FD001 training data only.

python 01_veri_yukleme/cmapss/loader.py --subset all
python 01_veri_yukleme/cmapss/loader.py --subset FD001 --split test
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Eksik Python paketi. Bu dosyayi calistirdiginiz Python ortaminda "
        "numpy ve pandas kurulu olmali: python -m pip install numpy pandas"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMAPSSData"
DATA_URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
FILE_SHA256 = json.loads(Path(__file__).with_name("cmapss_checksums.json").read_text())
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
INDEX_NAMES = ["unit_number", "time_in_cycles"]
SETTING_NAMES = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_NAMES = [f"sensor_{i}" for i in range(1, 22)]
COLUMN_NAMES = INDEX_NAMES + SETTING_NAMES + SENSOR_NAMES
EXPECTED_FILES = tuple(
    f"{prefix}_{subset}.txt"
    for subset in SUBSETS
    for prefix in ("train", "test", "RUL")
)


def file_digest(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(data_dir, required_files):
    """Obtain pinned data; never overwrite differing existing dataset files."""
    if not required_files or not set(required_files).issubset(EXPECTED_FILES):
        raise ValueError("Gecersiz veri dosyasi listesi.")
    data_dir = Path(data_dir).expanduser().resolve()
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = data_dir.parent / "CMAPSSData.zip"

    if archive.exists():
        if not archive.is_file() or file_digest(archive) != ARCHIVE_SHA256:
            raise ValueError(
                f"Onbellekteki arsiv beklenen surumle eslesmiyor: {archive}\n"
                "Dosya otomatik silinmedi. Arsivi inceleyin veya baska yere tasiyin."
            )
        print("Dogrulanmis yerel arsiv kullaniliyor.", flush=True)
    else:
        print("Veri indiriliyor: NASA PCoE / Zenodo ...", flush=True)
        request = urllib.request.Request(
            DATA_URL, headers={"User-Agent": "RUL-research-project/1.0"}
        )
        with tempfile.TemporaryDirectory(dir=data_dir.parent) as tmp:
            partial = Path(tmp) / "download.zip"
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    with partial.open("wb") as destination:
                        shutil.copyfileobj(response, destination)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(
                    "Veri indirilemedi. Internet baglantisini ve kaynaga erisimi "
                    "kontrol edin. Alternatif: veri dosyalarini su klasore koyun: "
                    f"{data_dir}\nKaynak: https://zenodo.org/records/15346912"
                ) from exc
            if file_digest(partial) != ARCHIVE_SHA256:
                raise ValueError("Indirilen arsivin kontrol toplami eslesmedi; veri kullanilmadi.")
            if not zipfile.is_zipfile(partial):
                raise ValueError("Indirilen dosya gecerli bir ZIP degil.")
            partial.replace(archive)

    with tempfile.TemporaryDirectory(dir=data_dir.parent) as tmp:
        staged = Path(tmp)
        with zipfile.ZipFile(archive) as zipped:
            archive_names = zipped.namelist()
            for name in required_files:
                if archive_names.count(name) != 1:
                    raise ValueError(f"Arsivde beklenen dosya eksik veya tekrarli: {name}")
                with zipped.open(name) as source, (staged / name).open("wb") as destination:
                    shutil.copyfileobj(source, destination)

        for name in required_files:
            if file_digest(staged / name) != FILE_SHA256[name]:
                raise ValueError(f"Arsiv uyesinin SHA-256 degeri farkli: {name}")

        # Compare all existing targets before copying any missing file.
        for name in required_files:
            existing = data_dir / name
            if existing.is_symlink():
                raise ValueError(f"Veri hedefi sembolik bag olamaz: {existing}")
            if existing.exists():
                if not existing.is_file() or file_digest(existing) != file_digest(staged / name):
                    raise ValueError(
                        f"Mevcut dosya indirilen surumden farkli: {existing}\n"
                        "Uzerine yazilmadi; farkli veri surumleri karistirilmadi."
                    )
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in required_files:
            destination = data_dir / name
            if not destination.exists():
                (staged / name).replace(destination)
    print("Ham veri dosyalari hazir.", flush=True)


def ensure_data(data_dir, subset, split="train", auto_download=False):
    if subset not in SUBSETS or split not in ("train", "test"):
        raise ValueError("Gecersiz alt kume veya veri bolumu.")
    data_dir = Path(data_dir).expanduser().resolve()
    name = f"{split}_{subset}.txt"
    path = data_dir / name
    if path.is_symlink():
        raise ValueError(f"Veri dosyasi sembolik bag olamaz: {path}")
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Eksik veri dosyasi: {path}")
        download_dataset(data_dir, [name])
    if not path.is_file() or file_digest(path) != FILE_SHA256[name]:
        raise ValueError(f"Ham veri SHA-256 degeri beklenen surumle eslesmiyor: {path}")
    return path


def read_cmapss_file(path):
    """Validate raw inputs without sorting, scaling, filling or dropping rows."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {path}")
    frame = pd.read_csv(path, sep=r"\s+", header=None, dtype=np.float64)
    if frame.shape[1] != 26:
        raise ValueError(f"{path.name}: 26 sutun bekleniyordu; {frame.shape[1]} bulundu.")
    if frame.empty:
        raise ValueError(f"{path.name}: bos veri.")
    frame.columns = COLUMN_NAMES
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path.name}: eksik veya sonsuz deger.")
    for column in INDEX_NAMES:
        values = frame[column].to_numpy()
        if ((values < 1).any() or (values >= 2**63).any()
                or not np.equal(values, np.floor(values)).all()):
            raise ValueError(f"{path.name}: {column} pozitif tam sayi olmali.")
        frame[column] = frame[column].astype(np.int64)
    if frame.duplicated(INDEX_NAMES).any():
        raise ValueError(f"{path.name}: tekrarli motor-cevrim cifti.")
    if not np.array_equal(frame.sort_values(INDEX_NAMES).index.to_numpy(), np.arange(len(frame))):
        raise ValueError(f"{path.name}: motor/cevrim sirasi bozuk; otomatik siralanmadi.")
    for unit, group in frame.groupby("unit_number", sort=False):
        if not np.array_equal(group["time_in_cycles"].to_numpy(), np.arange(1, len(group) + 1)):
            raise ValueError(f"{path.name}: motor {unit} icin cevrim dizisi kesintili.")
    return frame


def load_data(data_dir=DEFAULT_DATA_DIR, subset="FD001", split="train", auto_download=False):
    """Load one verified split, without labels, scaling, selection or windows.

    Engine IDs are local to each subset AND split. Never join these frames
    using unit_number alone. Official RUL label files are not read here.
    """
    path = ensure_data(data_dir, subset, split, auto_download)
    return read_cmapss_file(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--subset", choices=(*SUBSETS, "all"), default="FD001")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--download", action="store_true", help="Eksik dosyayı sabit Zenodo sürümünden getir.")
    parser.add_argument("--summary", type=Path, help="Write validation summary as JSON.")
    args = parser.parse_args(argv)
    args.data_dir = args.data_dir.expanduser().resolve()
    try:
        records = []
        for subset in SUBSETS if args.subset == "all" else [args.subset]:
            frame = load_data(args.data_dir, subset, args.split, args.download)
            records.append({"subset": subset, "split": args.split,
                            "rows": len(frame), "columns": len(frame.columns),
                            "engines": int(frame.unit_number.nunique()),
                            "sha256": file_digest(args.data_dir / f"{args.split}_{subset}.txt")})
        summary = {"source_url": DATA_URL, "archive_sha256": ARCHIVE_SHA256,
                   "official_rul_labels_read": False, "preprocessing_applied": False,
                   "records": records}
        text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, pd.errors.ParserError) as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
