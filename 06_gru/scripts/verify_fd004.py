"""Rebuild FD004 validation windows and verify inner selection and outer refits."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paths import EDA, result_dir
from common import CANDIDATES, SEEDS, digest, predict, save, scores
from fd003_fd004.pipeline import load_subset, restore, windows
from model import GRURegressor
from scaler_validation import check_sensor_scalers
from train_fd002 import select_candidate

OUT = result_dir("fd004")


def read(path):
    return json.loads(path.read_text())


def main():
    from official_test import check_output
    check_output(OUT)
    torch.set_num_threads(1)
    protocol = read(OUT / "protocol.json")
    for name, checksum in protocol["source_hashes"].items():
        assert digest(ROOT / "src" / name) == checksum
    raw = load_subset("FD004", split="train")
    features = protocol["features"]
    counts = {"inner": 0, "refit": 0}
    for fold in protocol["folds"]:
        number = fold["fold"]
        records = {seed: [[] for _ in CANDIDATES] for seed in SEEDS}
        stages = [(f"inner_{s['fold']}", s) for s in fold["inner_folds"]] + [("refit", fold)]
        for stage, split in stages:
            prep = OUT / f"preprocessing/fold_{number}/{stage}/preprocessor.json"
            name = "outer_refit" if stage == "refit" else stage
            ref = EDA / f"results/fd004/preprocessing/condition_zscore/outer_{number}/{name}/preprocessor.json"
            state = read(prep)
            check_sensor_scalers(state, read(ref), raw, restore)
            assert state["fitted_engines"] == sorted(split["training_engines"])
            ids = split["validation_engines"]
            assert not set(ids) & set(state["fitted_engines"])
            values = restore(state).transform(raw[raw.unit_number.isin(ids)])
            x, meta, short = windows(values, features)
            assert short.empty
            for seed in SEEDS:
                base = OUT / f"seed_{seed}/fold_{number}"
                if stage == "refit":
                    candidates, winner, epochs = select_candidate(records[seed])
                    assert read(base / "selection.json") == dict(candidates=candidates, winner=winner, refit_epochs=epochs)
                    jobs = [(winner["candidate"] - 1, base / stage)]
                else:
                    jobs = [(i, base / stage / f"candidate_{i+1}") for i in range(len(CANDIDATES))]
                for i, folder in jobs:
                    rec = read(folder / "result.json")
                    assert all(digest(folder / p) == sha for p, sha in rec["files"].items())
                    assert rec["training_engines"] == state["fitted_engines"] and rec["recipe"] == CANDIDATES[i]
                    model = GRURegressor(len(features), rec["recipe"])
                    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
                    pred = predict(model, x)
                    actual = scores(meta.target.to_numpy(), pred, meta.unit_number.to_numpy())
                    history = pd.read_csv(folder / "history.csv")
                    if stage == "refit":
                        assert len(history) == epochs == rec["epochs_run"] and rec["validation_engines"] == []
                        assert "validation_rmse" not in history
                        saved = pd.read_csv(base / "predictions.csv")
                        np.testing.assert_array_equal(saved[["unit_number","end_cycle","target"]], meta[["unit_number","end_cycle","target"]])
                        np.testing.assert_allclose(saved.prediction, pred, atol=2e-5, rtol=0)
                        for k, v in actual.items():
                            np.testing.assert_allclose(v, read(base / "selected.json")["evaluation"][k])
                        counts["refit"] += 1
                    else:
                        assert rec["validation_engines"] == sorted(ids)
                        assert rec["best_epoch"] == history.validation_rmse.idxmin() + 1
                        np.testing.assert_allclose(actual["engine_rmse"], rec["inner_rmse"], atol=1e-5, rtol=0)
                        records[seed][i].append(rec)
                        counts["inner"] += 1
        print("Verified fold", number, counts, flush=True)
    assert counts == {"inner": 600, "refit": 25}
    combined = pd.concat([pd.read_csv(OUT / f"seed_{s}/fold_{f}/predictions.csv") for s in SEEDS for f in range(1, 6)], ignore_index=True)
    pd.testing.assert_frame_equal(combined, pd.read_csv(OUT / "oof_predictions.csv"))
    seeds = pd.read_csv(OUT / "seed_scores.csv").set_index("seed")
    for seed, g in combined.groupby("seed"):
        for k, value in scores(g.target.to_numpy(), g.prediction.to_numpy(), g.unit_number.to_numpy()).items():
            np.testing.assert_allclose(value, seeds.loc[seed, k])
    for k, rec in read(OUT / "summary.json")["metrics"].items():
        np.testing.assert_allclose([rec["mean"], rec["seed_std"]], [seeds[k].mean(), seeds[k].std()])
    save(OUT / "verification.json", dict(passed=True, verified_checkpoints=counts, verified_preprocessors=20,
                                         verified_selections=25, outer_predictions=len(combined), official_test_used=False))


if __name__ == "__main__":
    main()
