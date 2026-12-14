"""Shared FD001 windows and persisted engine folds for independent models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from data_loader import load_data, DEFAULT_DATA_DIR, file_digest
from fd001_preprocessing import FEATURES
from rul_labels import add_train_rul

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 40
CAP = 125
SEED = 42


def windows(frame, window=WINDOW, cap=CAP):
    """Causal windows, oldest to newest. Labels are never input features."""
    xs, records = [], []
    for unit, engine in frame.groupby('unit_number', sort=True):
        cycles = engine.time_in_cycles.to_numpy()
        if len(cycles) == 0 or not np.array_equal(cycles, np.arange(1, len(cycles) + 1)):
            raise ValueError('Each engine must be ordered with consecutive cycles from one.')
        if len(engine) < window:
            raise ValueError('Short histories require an explicit policy; no silent engine removal.')
        values = engine[FEATURES].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite sensor values.')
        for end in range(window - 1, len(engine)):
            xs.append(values[end-window+1:end+1])
            raw_rul = int(engine.RUL.iloc[end])
            records.append((int(unit), int(cycles[end]), raw_rul, min(raw_rul, cap)))
    return np.stack(xs), pd.DataFrame(records, columns=['unit_number', 'end_cycle', 'raw_RUL', 'target'])


def engine_splits(units, n_splits, seed):
    units = np.array(sorted(set(int(x) for x in units)))
    result = []
    for i, (tr, va) in enumerate(KFold(n_splits, shuffle=True, random_state=seed).split(units), 1):
        result.append({'fold': i, 'training_engines': units[tr].tolist(),
                       'validation_engines': units[va].tolist()})
    return result


def prepare_experiment(manifest_path=ROOT / 'results/fd001_folds.json'):
    raw = load_data(DEFAULT_DATA_DIR, subset='FD001', split='train', auto_download=False)
    x, meta = windows(add_train_rul(raw))
    folds = engine_splits(raw.unit_number, 5, SEED)
    for fold in folds:
        fold['inner_folds'] = engine_splits(fold['training_engines'], 3, SEED + fold['fold'])
    manifest = {'subset': 'FD001', 'source_sha256': file_digest(DEFAULT_DATA_DIR / 'train_FD001.txt'),
                'seed': SEED, 'splitter': 'KFold on sorted unique engine IDs, shuffle=True',
                'window': WINDOW, 'stride': 1, 'rul_cap': CAP, 'features': FEATURES,
                'window_order': 'oldest_to_newest_then_sensor_order', 'windows': len(meta),
                'official_test_used': False, 'folds': folds}
    manifest_path = Path(manifest_path)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError('Existing shared fold manifest differs; refusing to replace it.')
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return x, meta, manifest


def metrics(frame):
    error = frame.prediction.to_numpy() - frame.target.to_numpy()
    engine = frame.assign(squared_error=error**2, absolute_error=abs(error)).groupby('unit_number').agg(
        mse=('squared_error', 'mean'), mae=('absolute_error', 'mean'))
    return {'rmse': float(np.sqrt(np.mean(error**2))), 'mae': float(np.mean(abs(error))),
            'engine_mean_rmse': float(np.sqrt(engine.mse).mean()),
            'engine_mean_mae': float(engine.mae.mean())}
