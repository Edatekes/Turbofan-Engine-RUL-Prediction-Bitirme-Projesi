"""FD004 nested GRU training using the multi-condition GRU fitting protocol."""
import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from gru_lock import process_lock

import numpy as np
import pandas as pd
import torch

import train_fd002 as gru
from common import digest, save, scores
from paths import EDA, ROOT, result_dir
from fd003_fd004.pipeline import load_subset, prepare_split
from data_loader import FILE_SHA256
from scaler_validation import check_sensor_scalers

OUT = result_dir("fd004")
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21)]


def configure_worker():
    # run_inner and run_refit share the fitting code and read this worker's data.
    gru.OUT = OUT
    gru.CACHE = OUT / "cache"
    gru.FEATURES = FEATURES
    torch.set_num_threads(1)


def prepare():
    raw = load_subset("FD004", split="train")
    fold_path = EDA / "results/fd004/preprocessing/folds.json"
    folds = json.loads(fold_path.read_text())["folds"]
    config = dict(gru.CFG, refit="median best epoch of winning candidate; fresh outer training engines")
    protocol = dict(dataset="FD004", config=config, features=FEATURES, folds=folds,
                    source_sha256=FILE_SHA256["train_FD004.txt"], folds_sha256=digest(fold_path),
                    source_hashes={p: digest(ROOT / "src" / p) for p in
                                   ["train_fd004.py", "train_fd002.py", "model.py", "common.py", "paths.py"]})
    path = OUT / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == protocol, "Existing run uses a different protocol"
    else:
        save(path, protocol)
    for fold in folds:
        number = fold["fold"]
        for stage, split in [(f"inner_{i['fold']}", i) for i in fold["inner_folds"]] + [("refit", fold)]:
            tr, va = split["training_engines"], split["validation_engines"]
            assert not set(tr) & set(va)
            if stage != "refit":
                assert set(tr + va) == set(fold["training_engines"])
            dest = OUT / f"preprocessing/fold_{number}/{stage}"
            cache = gru.CACHE / f"fold_{number}/{stage}.npz"
            if (dest / "cache.json").exists() and cache.exists():
                assert digest(cache) == json.loads((dest / "cache.json").read_text())["sha256"]
                continue
            processor, (xa, ma, short_a), (xb, mb, short_b) = prepare_split(raw, tr, va, "condition_zscore", FEATURES)
            assert processor.engines == sorted(tr) and not len(short_a) and not len(short_b)
            refstage = "outer_refit" if stage == "refit" else stage
            reference = EDA / f"results/fd004/preprocessing/condition_zscore/outer_{number}/{refstage}/preprocessor.json"
            check_sensor_scalers(json.loads(reference.read_text()), processor.state(),
                                 raw, processor.from_state)
            meta = pd.concat([ma, mb], ignore_index=True).rename(columns={"RUL_raw": "raw_RUL"})
            meta["training"] = np.arange(len(meta)) < len(ma)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, x=np.concatenate([xa, xb]), y=meta.target.to_numpy(np.float32),
                     units=meta.unit_number.to_numpy(), tr=meta.training.to_numpy())
            save(dest / "preprocessor.json", processor.state())
            meta.to_csv(dest / "window_index.csv", index=False)
            save(dest / "cache.json", dict(sha256=digest(cache), training_windows=len(ma), validation_windows=len(mb),
                                           training_engines=tr, validation_engines=va))
            print(f"Prepared fold {number} {stage}", flush=True)
    save(OUT / "environment.json", dict(python=platform.python_version(), torch=torch.__version__,
                                         numpy=np.__version__, pandas=pd.__version__, device="cpu", threads_per_worker=1))


def summarize():
    folders = [OUT / f"seed_{s}/fold_{f}" for s in gru.SEEDS for f in range(1, 6)]
    frame = pd.concat([pd.read_csv(p / "predictions.csv") for p in folders], ignore_index=True)
    assert not frame.duplicated(["seed", "unit_number", "end_cycle"]).any()
    assert (frame.groupby("seed").unit_number.nunique() == 249).all()
    frame.to_csv(OUT / "oof_predictions.csv", index=False)
    table = pd.DataFrame([dict(seed=int(seed), **scores(g.target.to_numpy(), g.prediction.to_numpy(), g.unit_number.to_numpy()))
                          for seed, g in frame.groupby("seed")])
    table.to_csv(OUT / "seed_scores.csv", index=False)
    save(OUT / "selected_models.json", [json.loads((p / "selected.json").read_text()) for p in folders])
    save(OUT / "summary.json", dict(metrics={k: dict(mean=table[k].mean(), seed_std=table[k].std()) for k in table if k != "seed"},
                                    inner_fits=600, refits=25, official_test_used=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with process_lock(OUT / "run.lock"):
        configure_worker()
        prepare()
        tasks = [(f, s) for s in gru.SEEDS for f in range(1, 6)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker) as pool:
            list(pool.map(gru.run_inner, tasks))
            save(OUT / "inner_selection_complete.json", dict(selections=25, outer_evaluation_started=False))
            list(pool.map(gru.run_refit, tasks))
        summarize()
