"""Evaluate frozen outer GRU checkpoints on official C-MAPSS test engines."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import paths
from common import SEEDS, digest, predict, scores, save
from data_loader import DEFAULT_DATA_DIR, FILE_SHA256, load_data
from fd002.pipeline import ConditionPreprocessor, U, T
from model import GRURegressor


def read(path):
    return json.loads(path.read_text())


def test_windows(frame, values, labels):
    windows, rows = [], []
    for unit, group in frame.groupby(U):
        n = len(group)
        assert np.array_equal(group[T], np.arange(1, n + 1))
        sensors = values[group.index]
        grid = range(40, n + 1, 5)
        for end in sorted(set(grid) | {n}):
            window = sensors[max(0, end - 40):end]
            pad = 40 - len(window)
            windows.append(np.pad(window, ((pad, 0), (0, 0)), mode="edge"))
            rul = int(labels[unit - 1]) + n - end
            rows.append((unit, end, rul, min(125, rul), end == n, end in grid, pad))
    meta = pd.DataFrame(rows, columns=[U, "end_cycle", "raw_RUL", "target", "is_final", "is_stride5", "left_padding"])
    assert np.array_equal(meta.loc[meta.is_final, "raw_RUL"], labels)
    return np.asarray(windows, dtype=np.float32), meta


def check_output(out):
    root = ROOT / "runs"
    target = out.resolve()
    if target.is_relative_to(ROOT.parent) and (root.resolve() != root or not target.is_relative_to(root)):
        raise ValueError(f"Output must be inside {root}: {out}")


def evaluate(dataset, training_dir, out):
    check_output(out)
    torch.set_num_threads(1)
    raw = load_data(subset=dataset, split="test", auto_download=False).reset_index(drop=True)
    files = [DEFAULT_DATA_DIR / f"{kind}_{dataset}.txt" for kind in ("test", "RUL")]
    hashes = {p.name: digest(p) for p in files}
    assert all(FILE_SHA256[name] == h for name, h in hashes.items())
    labels = np.loadtxt(files[1], dtype=int)
    assert np.array_equal(np.unique(raw[U]), np.arange(1, len(labels) + 1))
    protocol = read(training_dir / "protocol.json")
    features = protocol["features"]
    assert protocol["source_sha256"] == FILE_SHA256[f"train_{dataset}.txt"]
    splits = protocol["folds"]
    if isinstance(splits, dict):
        splits = splits["folds"]
    predictions, metrics, provenance = [], [], []
    for split in splits:
        fold = split["fold"]
        for seed in SEEDS:
            base = training_dir / f"seed_{seed}/fold_{fold}"
            refit = base / "refit"
            rec = read(refit / "result.json")
            selected = read(base / "selected.json")
            weights = refit / "weights.pt"
            assert digest(weights) == rec["files"]["weights.pt"]
            assert selected["recipe"] == rec["recipe"] and rec["seed"] == seed
            assert rec["epochs_run"] == selected["refit_epochs"]
            if dataset == "FD001":
                scaler = refit / "scaler.json"
                state = read(scaler)
                values = (raw[features].to_numpy() - state["mean"]) / state["scale"]
            else:
                scaler = training_dir / f"preprocessing/fold_{fold}/refit/preprocessor.json"
                state = read(scaler)
                values = ConditionPreprocessor.from_state(state).transform(raw)[features].to_numpy()
            assert state["fitted_engines"] == rec["training_engines"] == sorted(split["training_engines"])
            x, meta = test_windows(raw, values, labels)
            model = GRURegressor(len(features), rec["recipe"])
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            meta["prediction"] = predict(model, x)
            assert np.isfinite(meta.prediction).all()
            meta["seed"], meta["fold"] = seed, fold
            predictions.append(meta)
            provenance.append(dict(seed=seed, fold=fold, weights=weights.relative_to(training_dir).as_posix(),
                                   weights_sha256=digest(weights), scaler=scaler.relative_to(training_dir).as_posix(),
                                   scaler_sha256=digest(scaler)))
            for scope, mask in [("official_last", meta.is_final), ("stride5", meta.is_stride5)]:
                q = meta[mask]
                metrics.append(dict(scope=scope, seed=seed, fold=fold, motors=q[U].nunique(), windows=len(q),
                                    **scores(q.target.to_numpy(), q.prediction.to_numpy(), q[U].to_numpy())))
    table = pd.DataFrame(metrics)
    assert len(provenance) == 25 and not table.duplicated(["scope", "seed", "fold"]).any()
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    table.to_csv(out / "model_scores.csv", index=False)
    seeds = table.groupby(["scope", "seed"])[["engine_rmse", "engine_mae"]].mean()
    seeds.to_csv(out / "seed_scores.csv")
    summary = seeds.groupby("scope").agg(rmse_mean=("engine_rmse", "mean"), rmse_std=("engine_rmse", "std"),
                                          mae_mean=("engine_mae", "mean"), mae_std=("engine_mae", "std"))
    summary.to_csv(out / "summary.csv")
    save(out / "provenance.json", dict(dataset=dataset, test_files=hashes, features=features, models=provenance))
    print(dataset, summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["FD001", "FD002", "FD004"])
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    training = args.training_dir or paths.result_dir(args.dataset.lower())
    evaluate(args.dataset, training, args.out or paths.result_dir(args.dataset.lower()) / "official_test")
