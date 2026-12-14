"""Prepare FD001's agreed sensor columns and raw RUL; no fitted transforms."""
import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

from data_loader import DEFAULT_DATA_DIR, SENSOR_NAMES, SETTING_NAMES, file_digest, load_data
from rul_labels import KEYS, add_train_rul, validate_train_rul

ROOT = Path(__file__).resolve().parents[1]
SENSOR_IDS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)
FEATURES = [f'sensor_{i}' for i in SENSOR_IDS]
TARGET = 'RUL'
COLUMNS = KEYS + FEATURES + [TARGET]
DEFAULT_OUTPUT_DIR = ROOT / 'data' / 'processed' / 'fd001'
DEFAULT_REPORT = ROOT / 'reports' / 'fd001_preprocessing.json'


def prepare_fd001(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR,
                  report_path=DEFAULT_REPORT):
    """Return the prepared table and manifest. Only FEATURES belong in model X.

    This is a fixed, user-approved feature list, not a selector fitted to data.
    All raw training engines remain together here; model folds are a later step.
    """
    data_dir = Path(data_dir).expanduser().resolve()
    raw = load_data(data_dir, subset='FD001', split='train', auto_download=False)
    source = data_dir / 'train_FD001.txt'
    source_hash = file_digest(source)
    table = add_train_rul(raw).loc[:, COLUMNS].copy()
    pd.testing.assert_frame_equal(table[KEYS + FEATURES], raw[KEYS + FEATURES], check_exact=True)
    validation = validate_train_rul(table)

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / 'train_FD001_prepared.csv.gz'
    # Preserve binary float values through CSV round-trip; fixed gzip timestamp.
    payload = table.to_csv(index=False, float_format='%.17g').encode('utf-8')
    target.write_bytes(gzip.compress(payload, mtime=0))
    restored = pd.read_csv(target, float_precision='round_trip', dtype=table.dtypes.to_dict())
    pd.testing.assert_frame_equal(restored, table, check_exact=True)
    if file_digest(source) != source_hash:
        raise ValueError('Raw input changed during preprocessing.')

    manifest = {
        'subset': 'FD001', 'split': 'train',
        'source_file': source.name, 'source_sha256': source_hash,
        'output_file': target.name, 'output_sha256': file_digest(target),
        'rows': len(table), 'engines': int(table.unit_number.nunique()),
        'columns': COLUMNS, 'feature_columns': FEATURES, 'key_columns': KEYS,
        'target_column': TARGET,
        'excluded_sensor_columns': [s for s in SENSOR_NAMES if s not in FEATURES],
        'excluded_setting_columns': SETTING_NAMES,
        'feature_selection': 'fixed_user_approved_fd001_14_sensors',
        'target_formula': 'max_cycle_per_engine - time_in_cycles',
        'scaler_fitted': False, 'scaled': False, 'target_cap': None,
        'windows_created': False, 'folds_created': False, 'models_trained': False,
        'smoothing_applied': False, 'rows_removed': 0,
        'test_data_used': False,
        'checks': {'keys_order_and_sensor_values_preserved': True,
                   'saved_table_exact_roundtrip': True, 'raw_source_unchanged': True,
                   'raw_rul': validation},
    }
    report_path = Path(report_path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return restored, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--report', type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    _, manifest = prepare_fd001(args.data_dir, args.output_dir, args.report)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
