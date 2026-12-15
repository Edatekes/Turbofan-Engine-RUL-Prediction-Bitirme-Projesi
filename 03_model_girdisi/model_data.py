"""Statik deneyler için motor bazında ayrılmış, kronolojik eğitim pencereleri."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler

ANALYSIS = Path(__file__).resolve().parents[1] / "02_eda_ve_on_isleme"
sys.path.insert(0, str(ANALYSIS / "src"))
from data_loader import COLUMN_NAMES, SUBSETS, load_data
from fd001_preprocessing import SENSOR_IDS
from fd003_fd004.pipeline import restore

MULTI_CONDITION = (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21)
PROFILES = {
    "FD001": (SENSOR_IDS, "standard_zscore"),
    "FD002": (MULTI_CONDITION, "condition_zscore"),
    "FD003": (tuple(range(1, 22)), "standard_zscore"),
    "FD004": (MULTI_CONDITION, "condition_zscore"),
}


def make_windows(frame, features):
    """Return sensor-only X, cycle-unit y, engine ID and endpoint separately."""
    blocks, targets, engines, endpoints = [], [], [], []
    for unit, group in frame.groupby("unit_number", sort=True):
        values = group[features].to_numpy(dtype=np.float32)
        if len(values) < 40:
            raise ValueError(f"Kısa eğitim motoru: {unit}")
        windows = np.lib.stride_tricks.sliding_window_view(values, 40, axis=0)
        end = np.arange(40, len(group) + 1, 5)
        blocks.append(windows[::5].transpose(0, 2, 1))
        targets.append(np.minimum(125, len(group) - end))
        engines.append(np.full(len(end), unit))
        endpoints.append(end)
    return dict(X=np.concatenate(blocks), y=np.concatenate(targets),
                unit_number=np.concatenate(engines), end_cycle=np.concatenate(endpoints))


def read_preprocessing(path, subset):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as error:
        if subset == "FD001":
            raise FileNotFoundError(
                f"FD001 motor bölmelerini içeren {path} dosyasını depodan geri yükleyin."
            ) from error
        if subset == "FD002":
            script = "scripts/fd002/prepare.py"
        else:
            script = f"scripts/fd003_fd004/prepare.py --subset {subset}"
        raise FileNotFoundError(
            f"{subset} için {path.name} bulunamadı. Ham veriyi indirdikten sonra "
            f"depo kökünde şu komutu çalıştırın.\npython 02_eda_ve_on_isleme/{script}\n"
            f"Eksik dosya: {path}"
        ) from error


def load_fold(subset, outer, inner=None):
    """Use an inner split for selection, or the outer refit split for assessment."""
    if subset not in PROFILES or outer not in range(1, 6) or (inner is not None and inner not in range(1, 4)):
        raise ValueError("Küme veya fold numarası geçersiz.")
    sensors, method = PROFILES[subset]
    features = [f"sensor_{number}" for number in sensors]
    results = ANALYSIS / "results"
    prep = results / subset.lower() / "preprocessing"
    path = results / "fd001_folds.json" if subset == "FD001" else prep / "folds.json"
    folds = read_preprocessing(path, subset)["folds"]
    outer_split = folds[outer - 1]
    split = outer_split if inner is None else outer_split["inner_folds"][inner - 1]
    raw = load_data(subset=subset, split="train", auto_download=False)
    train_ids = set(split["training_engines"])
    valid_ids = set(split["validation_engines"])
    population = set(raw.unit_number) if inner is None else set(outer_split["training_engines"])
    if train_ids & valid_ids or train_ids | valid_ids != population:
        raise ValueError("Motor bölmesi geçersiz.")
    train = raw[raw.unit_number.isin(train_ids)].copy()
    valid = raw[raw.unit_number.isin(valid_ids)].copy()
    if subset == "FD001":
        scaler = StandardScaler().fit(train[features].to_numpy())
        for frame in (train, valid):
            frame[features] = scaler.transform(frame[features].to_numpy(np.float32))
    else:
        stage = "outer_refit" if inner is None else f"inner_{inner}"
        state = read_preprocessing(prep / method / f"outer_{outer}" / stage / "preprocessor.json", subset)
        digest = hashlib.sha256(train[COLUMN_NAMES].to_numpy(float).tobytes()).hexdigest()
        if set(state["fitted_engines"]) != train_ids or state["fitted_input_sha256"] != digest:
            raise ValueError("Ön işlemci bu eğitim motorlarına ait değil.")
        scaler = restore(state)
        train, valid = scaler.transform(train), scaler.transform(valid)
    return features, make_windows(train, features), make_windows(valid, features)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", choices=SUBSETS)
    parser.add_argument("--outer", type=int, required=True)
    parser.add_argument("--inner", type=int)
    args = parser.parse_args()
    names, training, validation = load_fold(args.subset, args.outer, args.inner)
    print(json.dumps(dict(sensors=names, training=list(training["X"].shape),
                          validation=list(validation["X"].shape)), indent=2))
