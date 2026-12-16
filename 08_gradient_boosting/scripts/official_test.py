"""Official FD001/2/4 inference with fitted Gradient Boosting models."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fd001_gradient_boosting import metrics
from fd001_model_data import FEATURES, WINDOW, CAP
from data_loader import load_data, DEFAULT_DATA_DIR, FILE_SHA256, file_digest


from condition_window_cv import FEATURES as CONDITION_FEATURES, preprocessor


def sensors(dataset):
    return FEATURES if dataset == 'FD001' else CONDITION_FEATURES


def inputs(dataset, scaler_path=None):
    frame = load_data(subset=dataset, split='test', auto_download=False)
    if scaler_path is not None:
        state = json.loads(scaler_path.read_text())
        frame = preprocessor(dataset).from_state(state).transform(frame)
    label_path = DEFAULT_DATA_DIR / f'RUL_{dataset}.txt'
    assert file_digest(label_path) == FILE_SHA256[label_path.name]
    labels = np.loadtxt(label_path)
    assert np.array_equal(frame.unit_number.unique(), np.arange(1, len(labels) + 1))
    samples, records = [], []
    for unit, g in frame.groupby('unit_number'):
        n = len(g)
        assert np.array_equal(g.time_in_cycles, np.arange(1, n + 1))
        values = g[sensors(dataset)].to_numpy(np.float32)
        grid = range(WINDOW, n + 1, 5)
        for end in sorted(set(grid) | {n}):
            w = values[max(0, end-WINDOW):end]
            padding = WINDOW - len(w)
            samples.append(np.pad(w, ((padding, 0), (0, 0)), mode='edge').ravel())
            truth = int(labels[unit-1]) + n - end
            records.append((unit, end, truth, min(CAP, truth), end == n, end in grid, padding))
    meta = pd.DataFrame(records, columns=['unit_number', 'end_cycle', 'raw_RUL', 'target', 'is_final', 'is_stride5', 'left_padding'])
    np.testing.assert_array_equal(meta.loc[meta.is_final, 'raw_RUL'], labels)
    return np.stack(samples), meta


def check_output(out):
    root = ROOT / "runs"
    target = out.resolve()
    if target.is_relative_to(ROOT.parent) and (root.resolve() != root or not target.is_relative_to(root)):
        raise ValueError(f"Output must be inside {root}: {out}")


def evaluate(dataset, model_dir, out):
    check_output(out)
    frames, rows, artifacts = [], [], []
    for fold in range(1, 6):
        path = model_dir / f'fold_{fold}.joblib'
        scaler_path = None if dataset == 'FD001' else model_dir / f'fold_{fold}_scaler.json'
        x, meta = inputs(dataset, scaler_path)
        model = joblib.load(path)
        assert model.n_features_in_ == WINDOW * len(sensors(dataset))
        pred = meta.assign(fold=fold, prediction=model.predict(x))
        assert np.isfinite(pred.prediction).all()
        frames.append(pred)
        artifacts.append(dict(fold=fold, sha256=file_digest(path)))
        if scaler_path is not None:
            artifacts[-1]['scaler_sha256'] = file_digest(scaler_path)
        for scope, mask in [('official_last', pred.is_final), ('stride5', pred.is_stride5)]:
            subset = pred[mask]
            rows.append(dict(fold=fold, scope=scope, motors=subset.unit_number.nunique(), windows=len(subset), **metrics(subset)))
    scores = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out/'predictions.csv.gz', index=False)
    scores.to_csv(out/'fold_scores.csv', index=False)
    scores.groupby('scope').agg(rmse_mean=('rmse','mean'), rmse_std=('rmse','std'),
                                mae_mean=('mae','mean'), mae_std=('mae','std')).to_csv(out/'summary.csv')
    record = dict(dataset=dataset, models=artifacts, sensors=sensors(dataset), test_files={
        name: FILE_SHA256[name] for name in [f'test_{dataset}.txt', f'RUL_{dataset}.txt']})
    (out/'provenance.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['FD001','FD002','FD004'])
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    model_dir = ROOT/'runs/models' if args.dataset == 'FD001' else ROOT/'runs/models'/args.dataset.lower()
    evaluate(args.dataset, args.model_dir or model_dir, args.out or ROOT/'runs'/args.dataset.lower()/'official_test')
