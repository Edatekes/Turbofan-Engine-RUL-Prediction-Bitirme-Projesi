from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import data_loader
from fd001_preprocessing import COLUMNS, FEATURES, KEYS, prepare_fd001


@pytest.fixture
def raw_source(tmp_path, monkeypatch):
    raw_dir = tmp_path / 'raw'
    raw_dir.mkdir()
    # Include nonadjacent engine IDs and a lifetime above common RUL caps.
    rows = [[unit, cycle, 42.0, 0.84, 100.0] +
            [sensor + cycle / 7 for sensor in range(1, 22)]
            for unit, length in [(2, 3), (7, 152)] for cycle in range(1, length + 1)]
    raw = pd.DataFrame(rows, columns=data_loader.COLUMN_NAMES)
    raw['sensor_17'] = 390.0  # Integer-valued floats must retain their sensor dtype.
    source = raw_dir / 'train_FD001.txt'
    raw.to_csv(source, sep=' ', index=False, header=False, float_format='%.17g')
    monkeypatch.setitem(data_loader.FILE_SHA256, source.name, data_loader.file_digest(source))
    (raw_dir / 'test_FD001.txt').write_text('must not be read')
    (raw_dir / 'RUL_FD001.txt').write_text('must not be read')
    return raw_dir, tmp_path / 'prepared', tmp_path / 'report.json'


def test_preparation_preserves_rows_values_and_uncapped_labels(raw_source):
    data, out, report = raw_source
    before = {p.name: p.read_bytes() for p in data.iterdir()}
    table, manifest = prepare_fd001(data, out, report)
    original = data_loader.load_data(data, auto_download=False)
    assert table.columns.tolist() == COLUMNS
    assert len(FEATURES) == 14 and 'sensor_6' not in FEATURES
    assert not set(KEYS + ['RUL']).intersection(FEATURES)
    assert not set(data_loader.SETTING_NAMES).intersection(table.columns)
    pd.testing.assert_frame_equal(table[KEYS + FEATURES], original[KEYS + FEATURES], check_exact=True)
    assert table.groupby('unit_number').RUL.first().to_dict() == {2: 2, 7: 151}
    assert table.groupby('unit_number').RUL.last().eq(0).all()
    assert manifest['target_cap'] is None and not manifest['scaled']
    assert not manifest['windows_created'] and not manifest['folds_created']
    assert before == {p.name: p.read_bytes() for p in data.iterdir()}


def test_repeat_preparation_is_identical(raw_source):
    data, out, report = raw_source
    a, first = prepare_fd001(data, out, report)
    b, second = prepare_fd001(data, out, report)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert first == second


def test_modified_raw_file_is_rejected_before_output(raw_source):
    data, out, report = raw_source
    with (data / 'train_FD001.txt').open('a') as handle:
        handle.write('\n')
    with pytest.raises(ValueError, match='SHA-256'):
        prepare_fd001(data, out, report)
    assert not out.exists() and not report.exists()
