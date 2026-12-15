import numpy as np
import pandas as pd
from gru_preprocessing import T, U


def test_windows(frame, values, labels):
    windows, rows = [], []
    for unit, group in frame.groupby(U):
        n = len(group)
        assert np.array_equal(group[T], np.arange(1, n + 1))
        sensors = values[group.index]
        grid = range(40, n + 1, 5)
        for end in sorted(set(grid) | {n}):
            window = sensors[max(0, end - 40) : end]
            pad = 40 - len(window)
            windows.append(np.pad(window, ((pad, 0), (0, 0)), mode="edge"))
            rul = int(labels[unit - 1]) + n - end
            rows.append((unit, end, rul, min(125, rul), end == n, end in grid, pad))
    meta = pd.DataFrame(
        rows,
        columns=[U, "end_cycle", "raw_RUL", "target", "is_final", "is_stride5", "left_padding"],
    )
    assert np.array_equal(meta.loc[meta.is_final, "raw_RUL"], labels)
    return np.asarray(windows, dtype=np.float32), meta
