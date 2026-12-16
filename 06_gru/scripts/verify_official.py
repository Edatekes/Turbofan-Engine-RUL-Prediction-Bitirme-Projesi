"""Check every official prediction row, target, scope and reported aggregate."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from official_test import check_output, paths, ROOT, SEEDS, DEFAULT_DATA_DIR, FILE_SHA256, digest, read, save


def test_hashes(out):
    files = ('summary.csv', 'provenance.json', 'predictions.csv.gz', 'model_scores.csv', 'seed_scores.csv')
    return {name: digest(out / name) for name in files}


def verify(dataset, training, out):
    check_output(out)
    frame = pd.read_csv(out / "predictions.csv.gz")
    audit = read(out / "provenance.json")
    assert audit["dataset"] == dataset
    for name, sha in audit["test_files"].items():
        assert sha == digest(DEFAULT_DATA_DIR / name) == FILE_SHA256[name]
    labels = np.loadtxt(DEFAULT_DATA_DIR / f"RUL_{dataset}.txt", dtype=int)
    raw = np.loadtxt(DEFAULT_DATA_DIR / f"test_{dataset}.txt", usecols=(0, 1), dtype=int)
    lengths = pd.Series(raw[:, 1], index=raw[:, 0]).groupby(level=0).max()
    rows = [(u, end) for u, n in lengths.items() for end in sorted({n, *range(40, n + 1, 5)})]
    unit, end = np.array(rows).T
    n = lengths.loc[unit].to_numpy()
    truth = labels[unit - 1] + n - end
    table = pd.read_csv(out / "model_scores.csv").set_index(["seed", "fold", "scope"])
    keys = {(s, f) for s in SEEDS for f in range(1, 6)}
    assert set(frame.groupby(["seed", "fold"]).groups) == keys
    assert len(table) == 50 and table.index.is_unique
    manifest = audit["models"]
    assert len(manifest) == 25 and {(r["seed"], r["fold"]) for r in manifest} == keys
    for r in manifest:
        for key in ["weights", "scaler"]:
            assert digest(training / r[key]) == r[key + "_sha256"]
    for (seed, fold), g in frame.groupby(["seed", "fold"]):
        np.testing.assert_array_equal(g[["unit_number", "end_cycle"]], rows)
        np.testing.assert_array_equal(g.raw_RUL, truth)
        np.testing.assert_array_equal(g.target, np.minimum(truth, 125))
        np.testing.assert_array_equal(g.left_padding, np.maximum(0, 40 - end))
        np.testing.assert_array_equal(g.is_final, end == n)
        np.testing.assert_array_equal(g.is_stride5, (end >= 40) & ((end - 40) % 5 == 0))
        for scope, mask in [("official_last", g.is_final), ("stride5", g.is_stride5)]:
            q = g[mask]
            err = q.prediction - q.target
            m = table.loc[seed, fold, scope]
            actual = [np.sqrt(err.pow(2).groupby(q.unit_number).mean().mean()),
                      err.abs().groupby(q.unit_number).mean().mean(), np.sqrt(err.pow(2).mean()), err.abs().mean()]
            np.testing.assert_allclose(actual, m[["engine_rmse", "engine_mae", "window_rmse", "window_mae"]], rtol=1e-7)
            assert m.motors == q.unit_number.nunique() and m.windows == len(q)
    seeds = table.groupby(["scope", "seed"])[["engine_rmse", "engine_mae"]].mean()
    np.testing.assert_allclose(seeds, pd.read_csv(out / "seed_scores.csv").set_index(["scope", "seed"]).loc[seeds.index])
    summary = pd.read_csv(out / "summary.csv").set_index("scope")
    for scope, group in seeds.groupby("scope"):
        np.testing.assert_allclose(summary.loc[scope], [group.engine_rmse.mean(), group.engine_rmse.std(),
                                                       group.engine_mae.mean(), group.engine_mae.std()])
    save(out / "verification.json", dict(passed=True, test_sha256=test_hashes(out), dataset=dataset, outer_models=25, motors=len(labels),
                                          prediction_rows=len(frame), padded_final_motors=int((lengths < 40).sum()),
                                          scopes=["official_last", "stride5"], test_used_for_selection=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["FD001", "FD002", "FD004"])
    p.add_argument("--training-dir", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    training = a.training_dir or paths.result_dir(a.dataset.lower())
    verify(a.dataset, training, a.out or paths.result_dir(a.dataset.lower()) / "official_test")
