"""Audit test labels, endpoint coverage, fold metrics and final-window inference."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from official_test import check_output, ROOT, sensors, preprocessor, DEFAULT_DATA_DIR, FILE_SHA256, file_digest, load_data


def test_hashes(out):
    files = ('summary.csv', 'provenance.json', 'predictions.csv.gz', 'fold_scores.csv')
    return {name: file_digest(out / name) for name in files}


def verify(dataset, model_dir, out):
    check_output(out)
    meta = pd.read_csv(out/'predictions.csv.gz', float_precision='round_trip')
    summary = pd.read_csv(out/'summary.csv').set_index('scope')
    table = pd.read_csv(out/'fold_scores.csv').set_index(['scope','fold'])
    record = json.loads((out/'provenance.json').read_text())
    assert record['dataset'] == dataset and record['sensors'] == sensors(dataset)
    assert sorted(r['fold'] for r in record['models']) == list(range(1,6)) and list(sorted(meta.fold.unique())) == list(range(1,6))
    for name, h in record['test_files'].items():
        assert file_digest(DEFAULT_DATA_DIR/name) == h == FILE_SHA256[name]
    raw = load_data(subset=dataset, split='test', auto_download=False)
    truth = np.loadtxt(DEFAULT_DATA_DIR/f'RUL_{dataset}.txt')
    lengths = raw.groupby('unit_number').size()
    keys = [(u,e) for u,n in lengths.items() for e in sorted({n,*range(40,n+1,5)})]
    assert set(table.index) == {(scope,f) for f in range(1,6) for scope in ('official_last','stride5')}
    for r in record['models']:
        f = r['fold']
        path = model_dir/f'fold_{f}.joblib'
        assert file_digest(path) == r['sha256']
        frame = raw
        if dataset != 'FD001':
            scaler_path = model_dir/f'fold_{f}_scaler.json'
            assert file_digest(scaler_path) == r['scaler_sha256']
            state = json.loads(scaler_path.read_text())
            frame = preprocessor(dataset).from_state(state).transform(raw)
        examples = []
        for _,g in frame.groupby('unit_number'):
            values = g[sensors(dataset)].iloc[-40:].to_numpy(np.float32)
            examples.append(np.pad(values, ((40-len(values),0),(0,0)), mode='edge').ravel())
        df = meta.loc[meta.fold==f].sort_values(['unit_number','end_cycle'])
        np.testing.assert_array_equal(df[['unit_number','end_cycle']],keys)
        n = df.unit_number.map(lengths)
        y = truth[df.unit_number-1]+n-df.end_cycle
        np.testing.assert_array_equal(df.raw_RUL,y)
        np.testing.assert_array_equal(df.target,np.minimum(y,125))
        np.testing.assert_array_equal(df.is_final,n==df.end_cycle)
        np.testing.assert_array_equal(df.is_stride5,(df.end_cycle>=40)&((df.end_cycle-40)%5==0))
        np.testing.assert_array_equal(df.left_padding,np.maximum(0,40-df.end_cycle))
        last = df[df.is_final]
        np.testing.assert_array_equal(last.raw_RUL,truth)
        np.testing.assert_allclose(joblib.load(path).predict(np.asarray(examples)),last.prediction,atol=1e-10,rtol=0)
        for scope, q in [('official_last',last),('stride5',df[df.is_stride5])]:
            err = q.prediction-q.target
            row = table.loc[scope,f]
            np.testing.assert_allclose([np.sqrt((err**2).mean()),err.abs().mean()],row[['rmse','mae']],atol=1e-10)
            assert row.motors == q.unit_number.nunique() and row.windows == len(q)
    for scope,g in table.groupby(level='scope'):
        np.testing.assert_allclose(summary.loc[scope],[g.rmse.mean(),g.rmse.std(),g.mae.mean(),g.mae.std()])
    (out/'verification.json').write_text(json.dumps(dict(passed=True, test_sha256=test_hashes(out), dataset=dataset, models=5,motors=len(truth),prediction_rows=len(meta),
        final_predictions_reproduced=True,all_endpoints_and_targets_verified=True,metrics_recomputed=True,
        short_final_histories=int((lengths<40).sum())),indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['FD001','FD002','FD004'])
    p.add_argument('--model-dir',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    folder=ROOT/'runs/models' if a.dataset=='FD001' else ROOT/'runs/models'/a.dataset.lower()
    verify(a.dataset,a.model_dir or folder,a.out or ROOT/'runs'/a.dataset.lower()/'official_test')
