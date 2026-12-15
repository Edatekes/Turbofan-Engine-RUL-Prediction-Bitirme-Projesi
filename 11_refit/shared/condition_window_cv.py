"""Outer-fold evaluation on condition-standardized C-MAPSS windows."""

import numpy as np
import pandas as pd
from condition_preprocessing import ConditionPreprocessor

FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21)]
WINDOW = 40


def preprocessor(dataset):
    if dataset not in ("FD002", "FD004"):
        raise ValueError(dataset)
    return ConditionPreprocessor


def arrays(frame):
    xs, rows = [], []
    for unit, group in frame.groupby("unit_number"):
        values = group[FEATURES].to_numpy(np.float32)
        xs.append(
            np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0).transpose(0, 2, 1)
        )
        for end in range(WINDOW, len(values) + 1):
            rul = len(values) - end
            rows.append((unit, end, rul, min(rul, 125)))
    meta = pd.DataFrame(rows, columns=["unit_number", "end_cycle", "raw_RUL", "target"])
    return np.concatenate(xs).reshape(len(meta), -1), meta
