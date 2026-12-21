"""Run official tests on locally trained CNNs, then publish a new comparison."""
import subprocess
import sys
from pathlib import Path

from layout import ARCHS, DATASETS, REPO, experiment_name

sys.path.insert(0, str(REPO.parent))
from attention_reports import resolve_training_dir


def main():
    scripts = Path(__file__).resolve().parent
    # Resolve every input before writing the first test result.
    try:
        jobs = [
            (ds, arch, resolve_training_dir(REPO / "runs", ds, arch, experiment_name(ds, arch)))
            for ds in DATASETS for arch in ARCHS
        ]
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for ds, arch, training in jobs:
        subprocess.run(
            [sys.executable, str(scripts / "official_test.py"), "--dataset", ds,
             "--architecture", arch, "--training-dir", str(training)],
            cwd=REPO, check=True,
        )
    subprocess.run([sys.executable, str(scripts / "report_project.py")], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
