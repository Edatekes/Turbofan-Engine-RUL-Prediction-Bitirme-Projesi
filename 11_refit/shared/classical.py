"""FD001 uses raw windows. FD002/4 use fold-specific condition scaling."""

import json

import joblib
import numpy as np
from assessment import evaluate_windows
from condition_window_cv import arrays, preprocessor
from data_loader import load_data
from fd001_model_data import metrics, prepare_experiment
from inference import inputs
from model import FIXED, build_model
from sklearn.svm import SVR


def train(key, ds, arch, row, fold, config, folder, smoke, cache):
    assert FIXED == config["fixed"]
    model = build_model(row["parameters"])
    ids = fold["training_engines"]
    if ds == "fd001":
        if "full" not in cache:
            cache["full"] = prepare_experiment()
        windows, meta, manifest = cache["full"]
        assert manifest["folds"] == config["folds"]
        use = meta.unit_number.isin(ids)
        x, y = windows[use].reshape(use.sum(), -1), meta.loc[use, "target"].to_numpy()
    else:
        if key == "svr":
            model = SVR(**FIXED, **row["parameters"])
        raw = load_data(subset=ds.upper())
        training = raw[raw.unit_number.isin(ids)]
        scaler = preprocessor(ds.upper())().fit(training)
        assert sorted(scaler.engines) == sorted(ids)
        (folder / "scaler.json").write_text(json.dumps(scaler.state(), allow_nan=False))
        x, meta = arrays(scaler.transform(training))
        y = meta.target.to_numpy()
    if smoke:
        x, y = x[::40], y[::40]
    model.fit(x, y)
    if key == "svr":
        assert (model.named_steps["svr"] if ds == "fd001" else model).fit_status_ == 0
    joblib.dump(model, folder / "model.joblib")
    np.testing.assert_array_equal(
        model.predict(x[:32]), joblib.load(folder / "model.joblib").predict(x[:32])
    )


def evaluate(key, ds, arch, row, config, folder):
    x, df = inputs(ds.upper(), None if ds == "fd001" else folder / "scaler.json")
    df["prediction"] = joblib.load(folder / "model.joblib").predict(x)
    return df, evaluate_windows(df, metrics)
