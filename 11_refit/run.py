"""Train only the selected outer-fold recipes. No selection or test-time tuning."""

import argparse
import hashlib
import importlib
import itertools
import json
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "shared"))
FAMILIES = dict(
    zip(
        ("cnn", "lstm", "gru", "svr", "gb", "hybrid"),
        (
            "01_cnn_attention",
            "02_lstm_attention",
            "03_gru",
            "04_svr",
            "05_gradient_boosting",
            "06_cnn_lstm_hibrit",
        ),
    )
)
SEEDS = (101, 211, 307, 1001, 2030)
CLASSIC = ("svr", "gb")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def catalog():
    for key, name in FAMILIES.items():
        for file in sorted((ROOT / name / "selected_parameters").glob("fd*/*.json")):
            yield key, file.parent.name, file.stem, file


def verify():
    manifest = read(ROOT / "manifest.json")
    for file, expected in manifest["files"].items():
        check(sha(ROOT / file) == expected, f"Dosya değişmiş: {file}")
    count = 0
    for family, ds, arch, file in catalog():
        check(file.relative_to(ROOT).as_posix() in manifest["files"], str(file))
        rows = read(file)
        seeds = [None] if family in CLASSIC else SEEDS
        grid = set(itertools.product(range(1, 6), seeds))
        check(
            len(rows) == len(grid) and {(r["fold"], r.get("seed")) for r in rows} == grid, str(file)
        )
        folds = read(ROOT / FAMILIES[family] / "config" / f"{ds}.json")["folds"]
        population = set(range(1, {"fd001": 100, "fd002": 260, "fd004": 249}[ds] + 1))
        held = set()
        for i, fold in enumerate(folds, 1):
            a, b = (set(fold[k]) for k in ("training_engines", "validation_engines"))
            check(
                fold["fold"] == i and not a & b and a | b == population and not held & b, str(file)
            )
            held.update(b)
        check(held == population and len(folds) == 5, str(file))
        for r in rows:
            if family not in CLASSIC:
                epochs = r.get("best_epochs", r.get("inner_best_epochs"))
                check(
                    len(epochs) == 3
                    and min(epochs) > 0
                    and statistics.median(epochs) == r["refit_epochs"],
                    str(file),
                )
                check(r.get("architecture", arch) == arch, str(file))
        count += len(rows)
    check(count == 905, "Eksik seçim kaydı")
    return count


def report(base, recs, classic):
    import pandas as pd

    scores = pd.DataFrame(recs)
    keys = (
        ["rmse", "mae", "engine_mean_rmse", "engine_mean_mae"]
        if classic
        else ["engine_rmse", "engine_mae", "window_rmse", "window_mae"]
    )
    scores.to_csv(base / "scores.csv", index=False)
    grouped = scores if classic else scores.groupby(["scope", "seed"])[keys].mean().reset_index()
    if not classic:
        grouped.to_csv(base / "seed_scores.csv", index=False)
    stats = ["mean", "std"] if grouped.groupby("scope").size().min() > 1 else ["mean"]
    summary = grouped.groupby("scope")[keys].agg(stats)
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(base / "summary.csv")
    print(summary.to_string())


def main():
    if not __debug__:
        raise SystemExit("Python -O desteklenmiyor.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "verify", "train", "test", "all", "smoke"])
    parser.add_argument("family", choices=FAMILIES, nargs="?")
    parser.add_argument("dataset", type=str.lower, choices=["fd001", "fd002", "fd004"], nargs="?")
    parser.add_argument("architecture", nargs="?")
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    count = verify()
    if args.action == "verify":
        print(count, "seçim kaydı ve paket bütünlüğü doğrulandı.")
        return
    matches = [
        (k, d, a, p)
        for k, d, a, p in catalog()
        if (not args.family or k == args.family)
        and (not args.dataset or d == args.dataset)
        and (not args.architecture or a == args.architecture)
    ]
    if not matches:
        parser.error("Bu deney yok. python run.py list")
    if args.action == "list":
        for k, d, a, p in matches:
            print(k, d, a, len(read(p)))
        return
    if not args.dataset or len(matches) != 1:
        parser.error(
            "Model, veri kümesi ve birden çok mimari varsa mimari seçin. python run.py list"
        )
    key, ds, arch, path = matches[0]
    classic = key in CLASSIC
    if classic and args.seed:
        parser.error("Bu modelde seed seçilmez.")
    smoke = args.action == "smoke"
    if smoke:
        args.fold = args.fold or 1
        if not classic:
            args.seed = args.seed or SEEDS[0]
    rows = [
        r
        for r in read(path)
        if (not args.fold or args.fold == r["fold"]) and (not args.seed or args.seed == r["seed"])
    ]
    family = ROOT / FAMILIES[key]
    config = read(family / "config" / f"{ds}.json")
    sys.path[:0] = [str(family / "scripts"), str(family / "src" / ds), str(family / "src")]
    from data_loader import DEFAULT_DATA_DIR, FILE_SHA256

    for kind in ["train"] if args.action == "train" else ["train", "test", "RUL"]:
        file = DEFAULT_DATA_DIR / f"{kind}_{ds.upper()}.txt"
        if not file.is_file():
            parser.error("Önce python download_data.py çalıştırın.")
        check(sha(file) == FILE_SHA256[file.name], str(file))
    engine = importlib.import_module("refit")
    if (ROOT / "runs").is_symlink():
        raise ValueError("runs klasörü sembolik bağ olamaz.")
    base = ROOT / "runs" / ("smoke" if smoke else "full") / key / ds / arch
    run_id = sha(ROOT / "manifest.json")
    output = []
    cache = {}
    for row in rows:
        fold = config["folds"][row["fold"] - 1]
        folder = base / f"fold_{row['fold']}" / (f"seed_{row['seed']}" if not classic else "model")
        check(folder.resolve().is_relative_to(ROOT / "runs"), "Geçersiz çıktı yolu")
        identity = dict(
            family=key, dataset=ds, architecture=arch, selection=row, smoke=smoke, package=run_id
        )
        print(key, ds, arch, folder.relative_to(base), flush=True)
        if not folder.exists():
            if args.action == "test":
                parser.error(f"Eğitim eksik: {folder}")
            folder.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                work = Path(tmp) / "model"
                work.mkdir()
                engine.train(key, ds, arch, row, fold, config, work, smoke, cache)
                files = {f.name: sha(f) for f in work.iterdir() if f.is_file()}
                save(work / "complete.json", dict(identity=identity, files=files))
                work.rename(folder)
        done = read(folder / "complete.json")
        expected = "model.joblib" if classic else "weights.pt"
        check(
            expected in done["files"]
            and done["identity"] == identity
            and all(sha(folder / n) == h for n, h in done["files"].items()),
            f"Kayıt uyuşmuyor: {folder}",
        )
        if args.action == "train":
            continue
        df, scores = engine.evaluate(key, ds, arch, row, config, folder)
        result = folder / "official_test"
        result.mkdir(exist_ok=True)
        df.to_csv(result / "predictions.csv.gz", index=False)
        save(result / "metrics.json", scores)
        for item in scores:
            output.append(dict(fold=row["fold"], seed=row.get("seed"), **item))
    if output:
        target = base / "official_test"
        if args.fold or args.seed:
            target = base / "partial" / f"fold_{args.fold or 'all'}_seed_{args.seed or 'all'}"
        target.mkdir(parents=True, exist_ok=True)
        report(target, output, classic)
    print("Tamamlandı:", base)


if __name__ == "__main__":
    main()
