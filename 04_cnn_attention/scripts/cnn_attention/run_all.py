"""Run official tests on locally trained CNNs, then publish a new comparison."""
import subprocess
import sys
from pathlib import Path

from layout import ARCHS, DATASETS, REPO, experiment_name


def main():
    scripts = Path(__file__).resolve().parent
    for ds in DATASETS:
        for arch in ARCHS:
            training = REPO / "runs" / ds / experiment_name(ds, arch)
            subprocess.run(
                [sys.executable, str(scripts / "official_test.py"), "--dataset", ds,
                 "--architecture", arch, "--training-dir", str(training)],
                cwd=REPO, check=True,
            )
    subprocess.run([sys.executable, str(scripts / "report_project.py")], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
