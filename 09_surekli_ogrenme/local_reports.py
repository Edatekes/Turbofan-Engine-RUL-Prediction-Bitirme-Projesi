"""Keep generated continual-learning reports separate from published artifacts."""
from pathlib import Path


def local_reports(section, *, create=False):
    section = Path(section).resolve()
    folder = section / "runs" / "local_reports"
    if folder.resolve() != folder:
        raise ValueError(f"Linked report directory: {folder}")
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir():
        raise FileNotFoundError(f"Run {section / 'report.py'} first: {folder}")
    if any(item.is_symlink() for item in folder.iterdir()):
        raise ValueError(f"Linked report files: {folder}")
    return folder
