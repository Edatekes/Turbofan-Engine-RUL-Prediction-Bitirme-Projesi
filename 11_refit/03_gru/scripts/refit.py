import json

import multi
import numpy as np
import single
import torch
from assessment import neural_scores
from common import predict, save, scores
from data_loader import DEFAULT_DATA_DIR, load_data
from fd001_model_data import prepare_experiment
from gru_preprocessing import ConditionPreprocessor, windows
from inference import test_windows
from model import GRURegressor


def train(key, ds, arch, row, fold, config, folder, smoke, cache):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids = fold["training_engines"]
    if cache.get("fold") != row["fold"]:
        raw = load_data(subset=ds.upper()).reset_index(drop=True)
        if ds == "fd001":
            x, meta, manifest = prepare_experiment()
            assert manifest["folds"] == config["folds"]
            x = single.scaled(raw, x, ids, folder)
            state = json.loads((folder / "scaler.json").read_text())
            mask = single.train_mask(meta, ids)
        else:
            raw["RUL_raw"] = (
                raw.groupby("unit_number").time_in_cycles.transform("max") - raw.time_in_cycles
            )
            raw["RUL_125"] = raw.RUL_raw.clip(upper=125)
            tr = raw[raw.unit_number.isin(ids)].copy()
            scaler = ConditionPreprocessor("condition_zscore").fit(tr)
            x, meta, short = windows(scaler.transform(tr), config["features"])
            assert short.empty
            state = scaler.state()
            mask = np.ones(len(x), bool)
        cache.update(fold=row["fold"], data=(x, meta, mask, state))
    x, meta, mask, state = cache["data"]
    assert sorted(ids) == state["fitted_engines"]
    save(folder / "scaler.json", state)
    module = single if ds == "fd001" else multi
    epochs = 1 if smoke else row["refit_epochs"]
    rec = module.fit(
        row["recipe"],
        row["seed"],
        x,
        meta.target.to_numpy(np.float32),
        meta.unit_number.to_numpy(),
        mask,
        None,
        folder,
        epochs=epochs,
    )
    assert rec["epochs_run"] == epochs


def evaluate(key, ds, arch, row, config, folder):
    torch.set_num_threads(1)
    features = config["features"]
    raw = load_data(subset=ds.upper(), split="test").reset_index(drop=True)
    labels = np.loadtxt(DEFAULT_DATA_DIR / f"RUL_{ds.upper()}.txt", dtype=int)
    state = json.loads((folder / "scaler.json").read_text())
    if ds == "fd001":
        values = (raw[features].to_numpy() - state["mean"]) / state["scale"]
    else:
        values = ConditionPreprocessor.from_state(state).transform(raw)[features].to_numpy()
    x, df = test_windows(raw, values, labels)
    model = GRURegressor(len(features), row["recipe"])
    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"))
    df["prediction"] = predict(model, x)
    return df, neural_scores(df, scores)
