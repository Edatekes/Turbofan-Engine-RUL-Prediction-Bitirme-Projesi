import json

import numpy as np
import pandas as pd
from condition_window_cv import FEATURES as CONDITION_FEATURES
from condition_window_cv import preprocessor
from data_loader import DEFAULT_DATA_DIR, FILE_SHA256, file_digest, load_data
from fd001_model_data import CAP, FEATURES, WINDOW


def sensors(dataset):
    return FEATURES if dataset == "FD001" else CONDITION_FEATURES


def inputs(dataset, scaler_path=None):
    frame = load_data(subset=dataset, split="test", auto_download=False)
    if scaler_path is not None:
        state = json.loads(scaler_path.read_text())
        frame = preprocessor(dataset).from_state(state).transform(frame)
    label_path = DEFAULT_DATA_DIR / f"RUL_{dataset}.txt"
    assert file_digest(label_path) == FILE_SHA256[label_path.name]
    labels = np.loadtxt(label_path)
    assert np.array_equal(frame.unit_number.unique(), np.arange(1, len(labels) + 1))
    samples, records = [], []
    for unit, g in frame.groupby("unit_number"):
        n = len(g)
        assert np.array_equal(g.time_in_cycles, np.arange(1, n + 1))
        values = g[sensors(dataset)].to_numpy(np.float32)
        grid = range(WINDOW, n + 1, 5)
        for end in sorted(set(grid) | {n}):
            w = values[max(0, end - WINDOW) : end]
            padding = WINDOW - len(w)
            samples.append(np.pad(w, ((padding, 0), (0, 0)), mode="edge").ravel())
            truth = int(labels[unit - 1]) + n - end
            records.append((unit, end, truth, min(CAP, truth), end == n, end in grid, padding))
    meta = pd.DataFrame(
        records,
        columns=[
            "unit_number",
            "end_cycle",
            "raw_RUL",
            "target",
            "is_final",
            "is_stride5",
            "left_padding",
        ],
    )
    np.testing.assert_array_equal(meta.loc[meta.is_final, "raw_RUL"], labels)
    return np.stack(samples), meta
