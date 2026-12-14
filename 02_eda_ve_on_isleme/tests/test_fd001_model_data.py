import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fd001_model_data import windows, engine_splits, metrics
from fd001_preprocessing import FEATURES
from rul_labels import add_train_rul


def test_windows_are_causal_and_engine_local_with_endpoint_capped_labels():
    rows = []
    for unit, length in [(1, 170), (2, 45)]:
        for cycle in range(1, length + 1):
            rows.append({'unit_number': unit, 'time_in_cycles': cycle,
                         **{sensor: unit * 10000 + cycle * 20 + j for j, sensor in enumerate(FEATURES)}})
    frame = add_train_rul(pd.DataFrame(rows))
    x, meta = windows(frame)
    assert x.shape == (137, 40, 14)
    assert meta.iloc[0].target == 125 and meta.iloc[0].raw_RUL == 130
    for i, record in meta.iterrows():
        source = frame[(frame.unit_number == record.unit_number) &
                       frame.time_in_cycles.between(record.end_cycle - 39, record.end_cycle)]
        np.testing.assert_array_equal(x[i], source[FEATURES].to_numpy())
        assert record.target == min(int(source.RUL.iloc[-1]), 125)
    # Later sensor values cannot affect an earlier input window.
    changed = frame.copy()
    changed.loc[(changed.unit_number == 1) & (changed.time_in_cycles > 40), FEATURES] = -999
    np.testing.assert_array_equal(windows(changed)[0][0], x[0])


def test_nested_folds_have_no_motor_overlap_and_cover_once():
    outer = engine_splits(range(1, 101), 5, 42)
    assert outer == engine_splits(range(100, 0, -1), 5, 42)
    validated = []
    for fold in outer:
        train, val = set(fold['training_engines']), set(fold['validation_engines'])
        assert len(train) == 80 and len(val) == 20 and not train & val
        validated.extend(val)
        inner_validated = []
        for inner in engine_splits(train, 3, 42 + fold['fold']):
            it, iv = set(inner['training_engines']), set(inner['validation_engines'])
            assert not it & iv and it | iv == train and not (it | iv) & val
            inner_validated.extend(iv)
        assert sorted(inner_validated) == sorted(train)
    assert sorted(validated) == list(range(1, 101))


def test_short_history_rejected_instead_of_silently_dropped():
    frame = pd.DataFrame({'unit_number': [1], 'time_in_cycles': [1], 'RUL': [0], **{s: [0.] for s in FEATURES}})
    with pytest.raises(ValueError, match='Short histories'):
        windows(frame)


def test_metrics_report_window_and_equal_engine_weighting_separately():
    frame = pd.DataFrame({'unit_number': [1, 1, 1, 2], 'target': [0]*4, 'prediction': [0, 0, 0, 4]})
    result = metrics(frame)
    assert result == {'rmse': 2., 'mae': 1., 'engine_mean_rmse': 2., 'engine_mean_mae': 2.}
