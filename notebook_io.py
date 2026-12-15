"""Conservative notebook publication for reports and explicitly requested rebuilds."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import nbformat


def add_rebuild_option(parser):
    parser.add_argument(
        "--rebuild-notebook",
        action="store_true",
        help="Mevcut notebook'u yedekleyip yeniden oluşturur.",
    )


def rebuild_requested():
    parser = argparse.ArgumentParser()
    add_rebuild_option(parser)
    return parser.parse_args().rebuild_notebook


def publish_notebook(path, document, *, rebuild=False):
    path = Path(path)
    if path.exists() and not rebuild:
        return
    if path.is_symlink():
        raise ValueError(f"Notebook bağlantısının üzerine yazılamaz: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbformat.from_dict(document)
    if nb.nbformat == 4 and nb.nbformat_minor >= 5:
        for index, cell in enumerate(nb.cells):
            cell.setdefault("id", f"result-{index}")
    nbformat.validate(nb)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        nbformat.write(nb, tmp)
        if not rebuild:
            # Exclusive creation also protects a notebook created during this report.
            try:
                stream = path.open("xb")
            except FileExistsError:
                return
            with stream:
                stream.write(tmp.read_bytes())
            return
        if path.exists():
            backup_dir = path.parent / ".notebook-backups"
            backup_dir.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=backup_dir, prefix=path.stem + "-", suffix=".ipynb", delete=False
            ) as backup:
                with path.open("rb") as original:
                    shutil.copyfileobj(original, backup)
            print(f"Notebook yedeği: {backup.name}")
        os.replace(tmp, path)
