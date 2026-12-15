"""Single writer per experiment and recoverable publication of test files."""

import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path


def local_path(root, path):
    """Reject redirected output and checkpoint locations, including Windows junctions."""
    current = root
    for part in (".", *path.relative_to(root).parts):
        current = current / part
        if part == ".." or current.is_symlink() or current.is_junction():
            raise ValueError(f"Geçersiz kayıt yolu: {current}")
    return path


@contextmanager
def experiment_lock(base):
    base.mkdir(parents=True, exist_ok=True)
    path = local_path(base, base / ".writer.lock")
    # The OS releases the lock on close, including abrupt process exit. Never
    # unlink the lock file: other processes must always see the same inode.
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Çalışma kilidi alınamadı: {base}. Aynı deney açık olabilir."
            ) from exc
        recover(base)
        yield


def recover(base):
    """Undo interrupted replacements under the writer lock. Backups survive a failed retry."""
    journal = local_path(base, base / ".publication.json")
    if not journal.exists():
        return
    plan = json.loads(journal.read_bytes())
    work = local_path(base, base / plan["work"])
    if work.parent != base or not work.name.startswith(".stage-"):
        raise ValueError(f"Geçersiz rapor kaydı: {journal}")
    for name, existed in reversed(plan["files"]):
        dest = local_path(base, base / name)
        if dest.name not in {
            "predictions.csv.gz",
            "metrics.json",
            "scores.csv",
            "seed_scores.csv",
            "summary.csv",
        }:
            raise ValueError(f"Geçersiz rapor dosyası: {dest}")
        if (work / "new" / name).exists():
            continue
        if existed:
            backup = local_path(work, work / "old" / name)
            restore = work / "restore.tmp"
            shutil.copyfile(backup, restore)
            os.replace(restore, dest)
        else:
            dest.unlink(missing_ok=True)
    journal.unlink()
    shutil.rmtree(work, ignore_errors=True)


@contextmanager
def staged_results(base):
    """Stage all predictions and summaries before replacing any published file."""
    work = Path(tempfile.mkdtemp(prefix=".stage-", dir=base))
    journal = base / ".publication.json"
    try:
        new = work / "new"
        new.mkdir()
        yield new
        files = []
        for path in sorted(new.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(new).as_posix()
            dest = local_path(base, base / name)
            files.append((name, dest.exists()))
            if dest.exists():
                backup = work / "old" / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dest, backup)
        plan = work / "plan.json"
        plan.write_text(json.dumps(dict(work=work.name, files=files)), encoding="utf-8")
        os.replace(plan, journal)
        try:
            for name, _ in files:
                dest = base / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(new / name, dest)
            journal.unlink()
        except BaseException:
            recover(base)
            raise
    finally:
        if not journal.exists():
            shutil.rmtree(work, ignore_errors=True)
