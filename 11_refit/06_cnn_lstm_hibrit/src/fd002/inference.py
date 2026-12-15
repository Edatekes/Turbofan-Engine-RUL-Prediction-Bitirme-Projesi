import numpy as np
import pandas as pd
from common import DATASET, NTEST, RAW_DIR, SENSORS, TEST_ROWS


def inputs(state):
    raw = np.loadtxt(RAW_DIR / f"test_{DATASET}.txt")
    labels = np.loadtxt(RAW_DIR / f"RUL_{DATASET}.txt")
    assert raw.shape == (TEST_ROWS, 26) and labels.shape == (NTEST,)
    assert np.isfinite(raw).all() and np.isfinite(labels).all() and (labels >= 0).all()
    assert np.array_equal(np.unique(raw[:, 0]), np.arange(1, NTEST + 1))
    from common import raw_frame
    from condition_preprocessing import ConditionPreprocessor

    frame = ConditionPreprocessor.from_state(state).transform(raw_frame(raw))
    values = frame[[f"sensor_{s}" for s in SENSORS]].to_numpy(np.float32)
    conditions = frame.condition.to_numpy()
    windows = []
    rows = []
    for u in range(1, NTEST + 1):
        mask = raw[:, 0] == u
        g = raw[mask]
        v = values[mask]
        cond = conditions[mask]
        length = len(g)
        assert np.array_equal(g[:, 1], np.arange(1, length + 1))
        endpoints = list(range(40, length + 1, 5)) if length >= 40 else [length]
        for end in sorted(set(endpoints + [length])):
            z = v[max(0, end - 40) : end]
            pad = 40 - len(z)
            if pad:
                z = np.concatenate([np.repeat(z[:1], pad, axis=0), z])
            cw = cond[max(0, end - 40) : end]
            truth = float(labels[u - 1] + length - end)
            windows.append(z)
            rows.append(
                dict(
                    unit_number=u,
                    end_cycle=end,
                    raw_RUL=truth,
                    target=min(125.0, truth),
                    is_stride5=end in endpoints,
                    is_final=end == length,
                    left_padding=pad,
                    condition=int(cond[end - 1]),
                    last_step_transition=bool(end > 1 and cond[end - 1] != cond[end - 2]),
                    window_transition_count=int(np.sum(cw[1:] != cw[:-1])),
                    conditions_in_window=int(len(np.unique(cw))),
                )
            )
    return np.stack(windows), pd.DataFrame(rows)
