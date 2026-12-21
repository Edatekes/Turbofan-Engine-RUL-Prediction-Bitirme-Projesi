"""Run the sequential and parallel CNN–LSTM experiments for one dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ("01_sirali", "02_paralel")


def check_output(path):
    # Reject links or junctions that redirect writes into published results.
    if path.resolve() != path:
        raise SystemExit(f"Çıktı yolu başka bir konuma yönlendiriliyor: {path}")


def worker(job):
    pipeline, out = job
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(out / ".mpl"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
    )
    with (out / "runner.log").open("ab") as log:
        for action in ("preflight", "run", "final-test"):
            result = subprocess.run(
                [sys.executable, str(pipeline), action, "--out", str(out)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            if result.returncode:
                return result.returncode
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str.lower, choices=("fd001", "fd002"),
                        default="fd001", help="Veri kümesi (varsayılan fd001)")
    parser.add_argument("model", nargs="?", choices=MODELS,
                        help="Belirtilmezse iki mimari birlikte çalışır.")
    args = parser.parse_args()
    names = (args.model,) if args.model else MODELS
    base = ROOT / "runs" / args.dataset
    status_file = base / "run_status.json"
    check_output(status_file)
    jobs = []
    for name in names:
        pipeline = ROOT / args.dataset / name / "scripts" / "pipeline.py"
        if not pipeline.is_file():
            parser.error(f"Eksik deney betiği: {pipeline}")
        out = base / name
        check_output(out)
        if out.exists():
            for path in out.rglob("*"):
                if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                    check_output(path)
        jobs.append((pipeline, out))

    print(f"Çıktı dizini: {base}", flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        status = dict(zip(names, pool.map(worker, jobs)))
    if not args.model:
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
    for name, code in status.items():
        if code:
            print(f"{name} başarısız. Günlük: {base / name / 'runner.log'}", file=sys.stderr)
    if any(status.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
