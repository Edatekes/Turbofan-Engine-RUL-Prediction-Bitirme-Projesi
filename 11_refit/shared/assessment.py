import numpy as np


def evaluate_windows(df, score):
    assert np.isfinite(df.prediction).all()
    assert df.is_final.sum() == df.unit_number.nunique()
    rows = []
    for scope, mask in [("official_last", df.is_final), ("stride5", df.is_stride5)]:
        part = df.loc[mask]
        rows.append(
            dict(scope=scope, motors=part.unit_number.nunique(), windows=len(part), **score(part))
        )
    return rows


def neural_scores(df, metric):
    def score(g):
        return metric(g.target.to_numpy(), g.prediction.to_numpy(), g.unit_number.to_numpy())

    return evaluate_windows(df, score)
