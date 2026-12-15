import numpy as np
import pandas as pd


def windows(raw, labels, values, conditions):
    xs = []
    rows = []
    for u in range(1, len(labels) + 1):
        idx = raw[:, 0] == u
        g = raw[idx]
        v = values[idx]
        c = conditions[idx]
        n = len(g)
        assert n and np.array_equal(g[:, 1], np.arange(1, n + 1))
        ends = list(range(40, n + 1, 5))
        for end in sorted(set(ends + [n])):
            z = v[max(0, end - 40) : end]
            pad = 40 - len(z)
            if pad:
                z = np.concatenate([np.repeat(z[:1], pad, axis=0), z])
            cw = c[max(0, end - 40) : end]
            truth = float(labels[u - 1] + n - end)
            xs.append(z)
            rows.append(
                dict(
                    unit_number=u,
                    end_cycle=end,
                    raw_RUL=truth,
                    target=min(125.0, truth),
                    is_stride5=end in ends,
                    is_final=end == n,
                    left_padding=pad,
                    condition=int(c[end - 1]),
                    last_step_transition=bool(end > 1 and c[end - 1] != c[end - 2]),
                    window_transition_count=int(np.sum(cw[1:] != cw[:-1])),
                )
            )
    return np.stack(xs), pd.DataFrame(rows)
