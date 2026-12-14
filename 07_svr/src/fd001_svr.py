"""Nested motor-group CV for a standalone FD001 SVR."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT.parent / '02_eda_ve_on_isleme'
sys.path.insert(0, str(EDA / 'src'))
from fd001_model_data import SEED, prepare_experiment, metrics
from data_loader import file_digest

# Predeclared compact search, not selected using outer validation scores.
CANDIDATES = [{'C': c, 'epsilon': epsilon} for c in (10.0, 100.0) for epsilon in (1.0, 5.0)]
FIXED = {'kernel': 'rbf', 'gamma': 'scale', 'tol': 0.001,
         'cache_size': 512, 'max_iter': -1, 'shrinking': True}
RESULTS = ROOT / 'runs/results'
ARTIFACTS = ROOT / 'runs/models'


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def build_model(params):
    return make_pipeline(StandardScaler(), SVR(**FIXED, **params))


def run_fold(args):
    x, meta, fold, run_id = args
    number = fold['fold']
    directory = RESULTS / f'fold_{number}'
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / 'summary.json'
    if done.exists():
        saved = json.loads(done.read_text())
        if saved['run_id'] != run_id:
            raise ValueError('Stale fold results: use a new output directory or explicitly remove generated results.')
        for name, digest in saved['output_sha256'].items():
            if file_digest(ROOT / name) != digest:
                raise ValueError('Saved output hash mismatch')
        return saved
    start = time.monotonic()
    units = meta.unit_number.to_numpy()
    y = meta.target.to_numpy()
    train = np.isin(units, fold['training_engines'])
    validation = np.isin(units, fold['validation_engines'])
    assert not (train & validation).any() and (train | validation).all()
    search = []
    for candidate, params in enumerate(CANDIDATES):
        for inner in fold['inner_folds']:
            inner_train = np.isin(units, inner['training_engines'])
            inner_val = np.isin(units, inner['validation_engines'])
            assert not (inner_train & inner_val).any()
            assert np.array_equal(inner_train | inner_val, train)
            model = build_model(params)
            model.fit(x[inner_train], y[inner_train])
            assert model.named_steps["svr"].fit_status_ == 0
            assert model.named_steps["standardscaler"].n_samples_seen_ == int(inner_train.sum())
            pred = meta.loc[inner_val].copy()
            pred['prediction'] = model.predict(x[inner_val])
            search.append({'candidate': candidate, 'inner_fold': inner['fold'], **params, **metrics(pred)})
            pd.DataFrame(search).to_csv(directory / 'inner_search.csv', index=False)
            print(f'fold={number} candidate={candidate} inner={inner["fold"]} complete', flush=True)
    searches = pd.DataFrame(search)
    scores = searches.groupby('candidate').rmse.mean()
    best = int(scores.idxmin())  # deterministic first candidate on exact ties
    model = build_model(CANDIDATES[best])
    model.fit(x[train], y[train])
    assert model.named_steps["svr"].fit_status_ == 0
    assert model.named_steps["standardscaler"].n_samples_seen_ == int(train.sum())
    pred = meta.loc[validation].copy()
    pred['fold'] = number
    pred['prediction'] = model.predict(x[validation])
    pred['constant_prediction'] = float(y[train].mean())
    pred.to_csv(directory / 'predictions.csv', index=False, float_format='%.17g')
    train_pred = meta.loc[train].copy()
    train_pred['prediction'] = model.predict(x[train])
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    artifact = ARTIFACTS / f'fold_{number}.joblib'
    joblib.dump(model, artifact)
    np.testing.assert_array_equal(joblib.load(artifact).predict(x[validation]), pred.prediction)
    constant = pred.drop(columns='prediction').rename(columns={'constant_prediction': 'prediction'})
    outputs = [directory / 'predictions.csv', directory / 'inner_search.csv', artifact]
    summary = {'run_id': run_id, 'fold': number, 'selected_candidate': best,
               'selected_parameters': CANDIDATES[best], 'inner_mean_rmse': float(scores[best]),
               'training_engines': len(fold['training_engines']), 'validation_engines': len(fold['validation_engines']),
               'training_windows': int(train.sum()), 'validation_windows': int(validation.sum()),
               'train': metrics(train_pred), 'validation': metrics(pred), 'constant_baseline': metrics(constant),
               'scaler_training_windows': int(model.named_steps['standardscaler'].n_samples_seen_),
               'support_vectors': int(model.named_steps['svr'].n_support_.sum()),
               'fit_status': int(model.named_steps['svr'].fit_status_),
               'seconds': time.monotonic() - start, 'artifact_reload_matches': True,
               'output_sha256': {str(p.relative_to(ROOT)): file_digest(p) for p in outputs}}
    write_json(done, summary)
    print(f'fold={number} FINISHED validation={summary["validation"]}', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--refit-only', action='store_true', help='Fit the five recorded outer-fold selections')
    args = parser.parse_args()
    x3, meta, manifest = prepare_experiment()
    x = x3.reshape(len(x3), -1)
    if args.refit_only:
        destination = ROOT / 'runs/refit'
        destination.mkdir(parents=True, exist_ok=True)
        for fold in manifest['folds']:
            number = fold['fold']
            reference = ROOT / 'results' / f'fold_{number}'
            summary = json.loads((reference / 'summary.json').read_text())
            model = build_model(summary['selected_parameters'])
            training = meta.unit_number.isin(fold['training_engines'])
            validation = meta.unit_number.isin(fold['validation_engines'])
            model.fit(x[training], meta.loc[training, 'target'].to_numpy())
            path = destination / f'fold_{number}.joblib'
            joblib.dump(model, path)
            expected = pd.read_csv(reference / 'predictions.csv', float_precision='round_trip')
            pd.testing.assert_frame_equal(expected[meta.columns], meta.loc[validation].reset_index(drop=True))
            np.testing.assert_allclose(joblib.load(path).predict(x[validation]), expected.prediction,
                                       rtol=0, atol=1e-10)
            print(f'Fold {number} verified', flush=True)
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    config = {'model': 'SVR', 'candidates': CANDIDATES, 'fixed_parameters': FIXED,
              'selection': 'minimum unweighted mean of three inner group-fold window RMSEs',
              'manifest_sha256': file_digest(EDA / 'results/fd001_folds.json'),
              'source_sha256': {p: file_digest((Path(__file__).parent if p == Path(__file__).name else EDA / 'src') / p) for p in
                                ['fd001_svr.py', 'fd001_model_data.py', 'fd001_preprocessing.py', 'data_loader.py', 'rul_labels.py']},
              'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                           'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'joblib': joblib.__version__},
              'scaler': 'StandardScaler per flattened lag-sensor feature, fit on current training windows only', 'official_test_used': False, 'prediction_clipping': False,
              'input_shape': list(x.shape), 'final_full_training_model_fitted': False}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    write_json(RESULTS / 'configuration.json', {**config, 'run_id': run_id})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        summaries = list(pool.map(run_fold, [(x, meta, f, run_id) for f in manifest['folds']]))
    oof = pd.concat([pd.read_csv(RESULTS / f'fold_{f["fold"]}/predictions.csv', float_precision='round_trip') for f in summaries])
    oof = oof.sort_values(['unit_number', 'end_cycle']).reset_index(drop=True)
    assert not oof.duplicated(['unit_number', 'end_cycle']).any()
    pd.testing.assert_frame_equal(oof[meta.columns], meta, check_dtype=False)
    oof.to_csv(RESULTS / 'oof_predictions.csv', index=False, float_format='%.17g')
    rows = [{'fold': s['fold'], **s['validation'], 'train_rmse': s['train']['rmse'],
             'baseline_rmse': s['constant_baseline']['rmse'], 'candidate': s['selected_candidate']} for s in summaries]
    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(RESULTS / 'fold_metrics.csv', index=False)
    engines = []
    for unit, frame in oof.groupby('unit_number'):
        engines.append({'unit_number': int(unit), 'fold': int(frame.fold.iloc[0]), 'windows': len(frame), **metrics(frame)})
    pd.DataFrame(engines).to_csv(RESULTS / 'engine_metrics.csv', index=False)
    constant = oof.drop(columns='prediction').rename(columns={'constant_prediction': 'prediction'})
    report = {'run_id': run_id, 'folds': summaries, 'oof': metrics(oof), 'constant_baseline_oof': metrics(constant),
              'fold_mean': fold_metrics[['rmse', 'mae', 'engine_mean_rmse', 'engine_mean_mae']].mean().to_dict(),
              'fold_sample_std': fold_metrics[['rmse', 'mae', 'engine_mean_rmse', 'engine_mean_mae']].std(ddof=1).to_dict(),
              'windows': len(oof), 'engines': int(oof.unit_number.nunique()),
              'fit_count': 5 * (len(CANDIDATES) * 3 + 1), 'official_test_used': False,
              'checks': {'each_window_validated_once': True, 'outer_engine_overlap': False,
                         'inner_splits_contained_in_outer_training': True, 'model_reload_prediction_match': True}}
    write_json(RESULTS / 'summary.json', report)
    print(json.dumps({k:v for k,v in report.items() if k != 'folds'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
