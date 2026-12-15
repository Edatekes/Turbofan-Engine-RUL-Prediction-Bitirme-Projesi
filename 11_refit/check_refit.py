"""Run the standalone training and inference checks. No external project required."""

import argparse
import math
import subprocess
import sys

from run import ROOT, catalog, read, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="Train one small example per experiment"
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Train six complete example fits and compare scores",
    )
    args = parser.parse_args()
    print("Seçim sayısı:", verify(), flush=True)
    if args.smoke:
        for key, dataset, arch, _ in catalog():
            subprocess.run(
                [sys.executable, str(ROOT / "run.py"), "smoke", key, dataset, arch], check=True
            )
    if args.reference:
        for example in read(ROOT / "reference_scores.json"):
            key, dataset, arch = example["experiment"]
            fold, seed = example["fold"], example["seed"]
            selection = [key, dataset, arch, "--fold", str(fold)]
            if seed is not None:
                selection.extend(["--seed", str(seed)])
            for action in ["train", "test"]:
                subprocess.run(
                    [sys.executable, str(ROOT / "run.py"), action, *selection], check=True
                )
            folder = (
                ROOT
                / "runs"
                / "full"
                / key
                / dataset
                / arch
                / f"fold_{fold}"
                / (f"seed_{seed}" if seed else "model")
            )
            actual = read(folder / "official_test/metrics.json")
            for row in actual:
                for metric, expected in example["scores"][row["scope"]].items():
                    if not math.isclose(row[metric], expected, abs_tol=1e-5, rel_tol=1e-6):
                        raise ValueError(
                            f"{key} {row['scope']} {metric}: {row[metric]} (referans {expected})"
                        )
            print("Referans doğrulandı:", key, flush=True)


if __name__ == "__main__":
    main()
