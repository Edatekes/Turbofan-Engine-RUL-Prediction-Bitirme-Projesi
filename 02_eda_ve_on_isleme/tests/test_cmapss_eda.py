"""Checks for training-only labels and condition-aware descriptive calculations."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cmapss_eda import SENSORS, SETTINGS, assign_conditions, load_training, within_condition_z


def test_train_only_rul_uses_each_engine_end(tmp_path, monkeypatch):
    # No test/RUL files are supplied; engines have different lifetimes.
    rows = [[u, c] + [0.0] * 24 for u, length in [(1, 3), (2, 5)] for c in range(1, length + 1)]
    np.savetxt(tmp_path / 'train_FD001.txt', rows)
    import data_loader
    monkeypatch.setitem(data_loader.FILE_SHA256, 'train_FD001.txt', data_loader.file_digest(tmp_path / 'train_FD001.txt'))
    frame = load_training('FD001', tmp_path)
    assert frame.RUL.tolist() == [2, 1, 0, 4, 3, 2, 1, 0]
    assert frame.groupby('unit_number').relative_age.max().eq(1).all()


def test_condition_z_removes_setting_offsets_preserves_within_group_trend():
    labels = pd.Series([0, 0, 0, 1, 1, 1], index=[10, 20, 30, 40, 50, 60])
    frame = pd.DataFrame({s: [0, 1, 2, 100, 101, 102] for s in SENSORS}, index=labels.index)
    frame['sensor_1'] = 42.0
    z = within_condition_z(frame, labels)
    assert z.index.equals(frame.index)
    assert z.sensor_1.isna().all()
    np.testing.assert_allclose(z.sensor_2, [-1, 0, 1, -1, 0, 1])


def test_conditions_depend_on_settings_not_sensors_or_rul():
    frame = pd.DataFrame({SETTINGS[0]: [0]*5 + [10]*5 + [30]*5,
                          SETTINGS[1]: [0]*5 + [1]*5 + [2]*5,
                          SETTINGS[2]: [100]*15, 'sensor_1': np.arange(15), 'RUL': np.arange(15)})
    labels, centers, _ = assign_conditions(frame, 3)
    changed = frame.assign(sensor_1=-999, RUL=12345)
    labels_again, centers_again, _ = assign_conditions(changed, 3)
    pd.testing.assert_series_equal(labels, labels_again)
    pd.testing.assert_frame_equal(centers, centers_again)
    assert labels.tolist() == [0]*5 + [1]*5 + [2]*5
