"""A single outer fit, using the original architecture and optimizer."""

import importlib
import json

import common as c
import fit
import numpy as np
import torch
from assessment import neural_scores
from data_loader import DEFAULT_DATA_DIR


def network(key, ds, arch):
    name = "model"
    if key == "hybrid":
        name = arch
    elif key == "cnn" and ds == "fd001" and arch == "cnn_self_attention_last":
        name = "last"
    return importlib.import_module(name)


def candidate(row):
    return {k: row[k] for k in ("architecture", "id", "lr", "hidden", "weight_decay") if k in row}


def train(key, ds, arch, row, fold, config, folder, smoke, cache):
    net = network(key, ds, arch)
    device = c.configure("cpu")
    if "raw" not in cache:
        cache["raw"] = c.load_data()
    raw, x, meta, manifest = cache["raw"]
    assert manifest == config
    ids = fold["training_engines"]
    if cache.get("fold") != row["fold"]:
        cache["scaled"] = c.scale(raw, x, ids)
        cache["fold"] = row["fold"]
    xx, sc = cache["scaled"]
    assert sorted(ids) == sc["fitted_engines"]
    fit.save(folder / "scaler.json", sc)
    budget = 1 if smoke else row["refit_epochs"]
    result = fit.fit(
        net.Model,
        net.optimizer,
        candidate(row),
        row["seed"],
        xx,
        meta,
        ids,
        None,
        folder,
        device,
        budget=budget,
    )
    assert result["best_epoch"] == budget


def evaluate(key, ds, arch, row, config, folder):
    import inference

    net = network(key, ds, arch)
    device = c.configure("cpu")
    state = json.loads((folder / "scaler.json").read_text())
    target = json.loads((folder / "target_scaler.json").read_text())
    assert state["fitted_engines"] == target["fitted_engines"]
    if key == "hybrid":
        x, df = inference.inputs(state)
        model = net.Model(candidate(row))
    else:
        raw = np.loadtxt(DEFAULT_DATA_DIR / f"test_{ds.upper()}.txt")
        labels = np.loadtxt(DEFAULT_DATA_DIR / f"RUL_{ds.upper()}.txt")
        if ds == "fd001":
            z = raw[:, np.array(c.SENSORS) + 4]
            values = ((z - state["mean"]) / state["scale"]).astype(np.float32)
            conditions = np.zeros(len(raw), int)
        else:
            from condition_preprocessing import ConditionPreprocessor

            scaled = ConditionPreprocessor.from_state(state).transform(c.raw_frame(raw))
            values = scaled[[f"sensor_{i}" for i in c.SENSORS]].to_numpy(np.float32)
            conditions = scaled.condition.to_numpy()
        x, df = inference.windows(raw, labels, values, conditions)
        np.testing.assert_array_equal(df.loc[df.is_final, "raw_RUL"], labels)
        model = net.Model(arch)
    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location=device))
    df["prediction"] = c.predict(model.to(device), x, device) * target["scale"] + target["mean"]
    return df, neural_scores(df, c.scores)
