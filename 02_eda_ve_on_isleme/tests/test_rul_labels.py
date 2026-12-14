import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rul_labels import add_train_rul, capped_rul, prepare_training_labels, validate_train_rul, loader


def test_per_engine_labels_keep_input_and_handle_single_cycle():
    original = pd.DataFrame({'unit_number': [2, 2, 2, 7], 'time_in_cycles': [1, 2, 3, 1], 'sensor': [4., 5., 6., 7.]})
    before = original.copy(deep=True)
    labeled = add_train_rul(original)
    assert labeled.RUL.tolist() == [2, 1, 0, 0]
    pd.testing.assert_frame_equal(original, before)
    stats = validate_train_rul(labeled)
    assert stats['terminal_zero_labels'] == 2
    assert stats['unit_decrease_steps'] == stats['expected_unit_decrease_steps'] == 2


@pytest.mark.parametrize('cycles', [[1, 1], [1, 3], [2, 3], [2, 1], [1, np.nan], [1, 1.5]])
def test_invalid_cycles_are_rejected_not_repaired(cycles):
    with pytest.raises(ValueError):
        add_train_rul(pd.DataFrame({'unit_number': [1, 1], 'time_in_cycles': cycles}))


def test_incorrect_or_capped_labels_cannot_pass_raw_validation():
    raw = add_train_rul(pd.DataFrame({'unit_number': [1]*4, 'time_in_cycles': [1, 2, 3, 4]}))
    raw['RUL'] = [2, 2, 1, 0]
    with pytest.raises(ValueError):
        validate_train_rul(raw)
    with pytest.raises(ValueError):
        add_train_rul(raw)


def test_cap_boundary_preserves_raw_and_terminal_zero():
    raw = pd.Series([0, 99, 100, 101, 200], name='RUL')
    candidate = capped_rul(raw, 100)
    assert candidate.tolist() == [0, 99, 100, 100, 100]
    assert raw.tolist() == [0, 99, 100, 101, 200]
    # Changed labels exclude equality; the plateau includes equality.
    assert raw.gt(100).sum() == 2
    assert raw.ge(100).sum() == 3
    with pytest.raises(ValueError):
        capped_rul(raw, 0)


def test_export_reads_only_train_and_is_repeatable(tmp_path, monkeypatch):
    data = tmp_path / 'raw'; data.mkdir()
    np.savetxt(data / 'train_FD001.txt', [[u, c] + [0.]*24 for u, n in [(1, 2), (2, 4)] for c in range(1, n+1)])
    (data / 'test_FD001.txt').write_text('must not be read')
    (data / 'RUL_FD001.txt').write_text('must not be read')
    monkeypatch.setitem(loader.FILE_SHA256, 'train_FD001.txt', loader.file_digest(data / 'train_FD001.txt'))
    original_reader = loader.read_cmapss_file
    reads = []
    def guarded(path):
        reads.append(Path(path).name)
        assert Path(path).name == 'train_FD001.txt'
        return original_reader(path)
    monkeypatch.setattr(loader, 'read_cmapss_file', guarded)
    out, reports = tmp_path / 'out', tmp_path / 'reports'
    labels, first = prepare_training_labels('FD001', data, out, reports)
    _, second = prepare_training_labels('FD001', data, out, reports)
    assert reads == ['train_FD001.txt', 'train_FD001.txt']
    assert first == second
    assert labels.columns.tolist() == ['unit_number', 'time_in_cycles', 'RUL']
    assert labels.RUL.tolist() == [1, 0, 3, 2, 1, 0]
    assert not first['capped'] and not first['windows_created'] and not first['test_data_used']
    assert json.loads((reports / 'train_FD001_manifest.json').read_text()) == first
