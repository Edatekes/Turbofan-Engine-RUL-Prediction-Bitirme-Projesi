"""Verify persisted predictions independently and render the completed experiment."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fd001_svr import ROOT, EDA, prepare_experiment, metrics
from data_loader import file_digest


from condition_window_cv import FEATURES, arrays, training_manifest
from data_loader import load_data
from official_test import check_output


def verify_condition(dataset):
    directory = ROOT / 'runs/results' / dataset.lower()
    models = ROOT / 'runs/models' / dataset.lower()
    config = json.loads((directory / 'configuration.json').read_text())
    report = json.loads((directory / 'summary.json').read_text())
    manifest = training_manifest(dataset)
    assert config['dataset'] == report['dataset'] == dataset
    assert config['train_sha256'] == manifest['source_sha256']
    assert config['outer_folds'] == manifest['folds'] and config['sensors'] == FEATURES
    assert not config['official_test_used'] and not report['official_test_used']
    raw = load_data(subset=dataset, split='train', auto_download=False)
    _, meta = arrays(raw)
    parts = []
    for fold in manifest['folds']:
        n = fold['fold']
        folder = directory / f'fold_{n}'
        record = json.loads((folder / 'summary.json').read_text())
        scaler = models / f'fold_{n}_scaler.json'
        assert file_digest(scaler) == record['scaler_sha256']
        assert file_digest(models / f'fold_{n}.joblib') == record['model_sha256']
        state = json.loads(scaler.read_text())
        assert state['method'] == config['scaler'] == 'condition_zscore'
        assert state['fitted_engines'] == sorted(fold['training_engines'])
        search = pd.read_csv(folder / 'inner_search.csv', float_precision='round_trip')
        assert len(search) == 12 and not search.duplicated(['candidate', 'inner_fold']).any()
        best = int(search.groupby('candidate').rmse.mean().idxmin())
        assert best == record['selected_candidate'] and record['selected_parameters'] == config['candidates'][best]
        saved = pd.read_csv(folder / 'predictions.csv', float_precision='round_trip')
        assert set(saved.fold) == {n} and set(saved.unit_number) == set(fold['validation_engines'])
        assert metrics(saved) == record['validation']
        parts.append(saved)
    combined = pd.concat(parts).sort_values(['unit_number', 'end_cycle']).reset_index(drop=True)
    oof = pd.read_csv(directory / 'oof_predictions.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(combined, oof)
    pd.testing.assert_frame_equal(meta, oof[meta.columns], check_dtype=False)
    assert metrics(oof) == report['oof']
    assert len(oof) == report['windows'] and oof.unit_number.nunique() == report['engines']
    print(dataset, 'CV verified')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', nargs='?', default='FD001', choices=['FD001', 'FD002', 'FD004'])
    dataset = parser.parse_args().dataset
    check_output(ROOT / 'runs/report')
    if dataset != 'FD001':
        return verify_condition(dataset)
    directory = ROOT / 'runs/results'
    report = json.loads((directory / 'summary.json').read_text())
    config = json.loads((directory / 'configuration.json').read_text())
    x, meta, manifest = prepare_experiment()
    flat = x.reshape(len(x), -1)
    oof = pd.read_csv(directory / 'oof_predictions.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(oof[meta.columns], meta, check_dtype=False)
    output = ROOT / 'runs/report'
    output.mkdir(parents=True, exist_ok=True)
    checks = []
    for fold in manifest['folds']:
        number = fold['fold']
        val = meta.unit_number.isin(fold['validation_engines'])
        tr = meta.unit_number.isin(fold['training_engines'])
        saved = pd.read_csv(directory / f'fold_{number}/predictions.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(saved[meta.columns].reset_index(drop=True), meta.loc[val].reset_index(drop=True))
        assert set(saved.fold) == {number}
        folder = directory / f'fold_{number}'
        fold_summary = json.loads((folder / 'summary.json').read_text())
        hashes = {Path(k.replace('\\', '/')).name: v for k, v in fold_summary['output_sha256'].items()}
        files = [folder / 'predictions.csv', folder / 'inner_search.csv', ROOT / 'runs/models' / f'fold_{number}.joblib']
        if hashes != {path.name: file_digest(path) for path in files}:
            raise ValueError(f'FD001 fold {number}: output checksum mismatch')
        model = joblib.load(ROOT / 'runs/models' / f'fold_{number}.joblib')
        scaler = model.named_steps['standardscaler']
        training_values = flat[tr].astype(np.float64)
        np.testing.assert_allclose(scaler.mean_, training_values.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaler.var_, training_values.var(axis=0), rtol=1e-10, atol=1e-12)
        assert scaler.n_samples_seen_ == int(tr.sum())
        assert model.named_steps['svr'].fit_status_ == 0
        np.testing.assert_array_equal(model.predict(flat[val]), saved.prediction)
        np.testing.assert_array_equal(oof.loc[val, 'prediction'], saved.prediction)
        np.testing.assert_array_equal(saved.constant_prediction, np.full(val.sum(), meta.loc[tr, 'target'].mean()))
        search = pd.read_csv(directory / f'fold_{number}/inner_search.csv')
        assert len(search) == 12 and len(search[['candidate', 'inner_fold']].drop_duplicates()) == 12
        selected = int(search.groupby('candidate').rmse.mean().idxmin())
        assert selected == fold_summary['selected_candidate']
        assert metrics(saved) == fold_summary['validation']
        checks.append({'fold': number, 'prediction_reload': True, 'selection_matches_inner_scores': True,
                       'validation_rows_and_labels_match': True, 'baseline_uses_training_only': True, 'scaler_statistics_match_training_only': True, 'solver_converged': True})
    assert metrics(oof) == report['oof']
    assert file_digest(EDA / 'results/fd001_folds.json') == config['manifest_sha256']
    bounds = {'negative_predictions': int((oof.prediction < 0).sum()),
              'engines_with_negative_predictions': int(oof.loc[oof.prediction < 0, 'unit_number'].nunique()),
              'above_cap_predictions': int((oof.prediction > 125).sum()),
              'min_prediction': float(oof.prediction.min()), 'max_prediction': float(oof.prediction.max())}
    (output / 'output_bounds.json').write_text(json.dumps(bounds, indent=2)+'\n')
    regimes = []
    for label, mask in [('0-30', oof.target <= 30), ('31-80', oof.target.between(31, 80)),
                        ('81-124', oof.target.between(81, 124)), ('125 (plateau)', oof.target == 125)]:
        part = oof.loc[mask]
        regimes.append({'target_range': label, 'windows': len(part), **metrics(part),
                        'mean_prediction_minus_target': float((part.prediction - part.target).mean())})
    pd.DataFrame(regimes).to_csv(output / 'rul_range_metrics.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    axes[0].hexbin(oof.target, oof.prediction, gridsize=45, mincnt=1, cmap='viridis')
    axes[0].plot([0,125], [0,125], 'r--')
    axes[0].set(xlabel='Capped true RUL', ylabel='OOF prediction', title='Held-out engine predictions')
    folds = pd.read_csv(directory / 'fold_metrics.csv')
    axes[1].plot(folds.fold, folds.train_rmse, 'o-', label='Training')
    axes[1].plot(folds.fold, folds.rmse, 'o-', label='Outer validation')
    axes[1].plot(folds.fold, folds.baseline_rmse, 'o--', label='Constant baseline')
    axes[1].set(xlabel='Outer fold', ylabel='RMSE', title='Training and validation gap')
    axes[1].legend()
    engines = pd.read_csv(directory / 'engine_metrics.csv')
    axes[2].hist(engines.rmse, bins=20)
    axes[2].set(xlabel='Per-engine OOF RMSE', ylabel='Engines', title='Error variation across 100 engines')
    fig.savefig(output / 'diagnostics.png', dpi=150)
    plt.close(fig)
    verification = {'fold_checks': checks, 'oof_recomputed_matches': True, 'fold_manifest_hash_matches': True,
                    'all_model_artifacts_reloaded': True, 'official_test_used': False,
                    'total_windows': len(oof), 'engines': int(oof.unit_number.nunique())}
    (output / 'validation.json').write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps({'verification': verification, 'regimes': regimes}, indent=2))


if __name__ == '__main__':
    main()
