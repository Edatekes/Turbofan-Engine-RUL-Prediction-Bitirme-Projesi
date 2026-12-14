"""Create per-cycle, uncapped labels from run-to-failure TRAIN files only.

No windows, splits, model preprocessing, test files or official test labels are used.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import data_loader as loader
KEYS = ['unit_number', 'time_in_cycles']
SCHEMA = KEYS + ['RUL']


def _validate_cycles(frame):
    if frame.empty or not all(k in frame for k in KEYS):
        raise ValueError('Nonempty engine and cycle columns are required.')
    for key in KEYS:
        values = frame[key].to_numpy(dtype=np.float64)
        if (not np.isfinite(values).all() or (values < 1).any()
                or (values >= 2**63).any() or not np.equal(values, np.floor(values)).all()):
            raise ValueError(f'{key} must contain finite positive integers.')
    if frame.duplicated(KEYS).any():
        raise ValueError('Duplicate engine/cycle pairs.')
    if not frame[KEYS].reset_index(drop=True).equals(
            frame.sort_values(KEYS)[KEYS].reset_index(drop=True)):
        raise ValueError('Engine/cycle rows must already be sorted.')
    for _, group in frame.groupby('unit_number', sort=False):
        if not np.array_equal(group.time_in_cycles.to_numpy(), np.arange(1, len(group) + 1)):
            raise ValueError('Cycles must start at one and be consecutive for each engine.')


def validate_train_rul(frame):
    """Reject incorrect labels rather than silently repairing or capping them."""
    _validate_cycles(frame)
    if 'RUL' not in frame:
        raise ValueError('RUL column is missing.')
    expected = frame.groupby('unit_number').time_in_cycles.transform('max') - frame.time_in_cycles
    if not np.array_equal(frame.RUL.to_numpy(), expected.to_numpy()):
        raise ValueError('RUL must equal the engine final cycle minus the current cycle.')
    return {
        'rows': len(frame), 'engines': int(frame.unit_number.nunique()),
        'missing_labels': int(frame.RUL.isna().sum()),
        'negative_labels': int(frame.RUL.lt(0).sum()),
        'terminal_zero_labels': int(frame.groupby('unit_number').tail(1).RUL.eq(0).sum()),
        'unit_decrease_steps': int(frame.groupby('unit_number').RUL.diff().eq(-1).sum()),
        'expected_unit_decrease_steps': len(frame) - int(frame.unit_number.nunique()),
        'rul_min': int(frame.RUL.min()), 'rul_max': int(frame.RUL.max()),
    }


def add_train_rul(frame):
    """Return a copy with raw RUL. Caller must supply run-to-failure training data."""
    _validate_cycles(frame)
    result = frame.copy()
    expected = result.groupby('unit_number').time_in_cycles.transform('max') - result.time_in_cycles
    if 'RUL' in result and not np.array_equal(result.RUL.to_numpy(), expected.to_numpy()):
        raise ValueError('Existing RUL differs; it was not overwritten.')
    result['RUL'] = expected.astype(np.int64)
    validate_train_rul(result)
    return result


def capped_rul(raw, cap):
    """Diagnostic alternative target; never replace the saved raw RUL."""
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap <= 0:
        raise ValueError('cap must be a positive integer.')
    if raw.empty or not np.isfinite(raw.to_numpy()).all() or raw.lt(0).any():
        raise ValueError('Raw RUL must be nonempty, finite and nonnegative.')
    return raw.clip(upper=int(cap))


def prepare_training_labels(subset, data_dir=None, output_dir=None, report_dir=None):
    if subset not in loader.SUBSETS:
        raise ValueError(f'Unknown subset: {subset}')
    data_dir = Path(data_dir) if data_dir is not None else loader.DEFAULT_DATA_DIR
    source = data_dir / f'train_{subset}.txt'
    # Missing input is explicit: provisioning/downloading is a separate operation.
    frame = add_train_rul(loader.load_data(data_dir, subset, split="train", auto_download=False))
    labels = frame[SCHEMA].astype('int64')
    output_dir = Path(output_dir) if output_dir is not None else ROOT / 'data' / 'processed' / 'rul_labels'
    report_dir = Path(report_dir) if report_dir is not None else ROOT / 'results' / 'rul_labels'
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f'train_{subset}_rul.csv.gz'
    # Fixed gzip metadata keeps repeated runs byte-identical.
    target.write_bytes(gzip.compress(labels.to_csv(index=False).encode('utf-8'), mtime=0))
    restored = pd.read_csv(target)
    pd.testing.assert_frame_equal(restored, labels.reset_index(drop=True))
    manifest = {
        'subset': subset, 'split': 'train', 'formula': 'max_cycle_per_engine - time_in_cycles',
        'source_file': source.name, 'source_sha256': loader.file_digest(source),
        'output_file': target.name, 'output_sha256': loader.file_digest(target),
        'columns': SCHEMA, 'dtypes': {c: str(labels[c].dtype) for c in SCHEMA},
        'capped': False, 'windows_created': False, 'test_data_used': False,
        'validation': validate_train_rul(restored),
    }
    (report_dir / f'train_{subset}_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return labels, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subsets', nargs='+', choices=loader.SUBSETS, default=list(loader.SUBSETS))
    parser.add_argument('--data-dir', type=Path, default=loader.DEFAULT_DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data' / 'processed' / 'rul_labels')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'results' / 'rul_labels')
    args = parser.parse_args(argv)
    for subset in args.subsets:
        _, manifest = prepare_training_labels(subset, args.data_dir, args.output_dir, args.report_dir)
        print(json.dumps({'subset': subset, **manifest['validation']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
