"""Nested motor-group evaluation on condition-standardized C-MAPSS windows."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from data_loader import load_data, file_digest, DEFAULT_DATA_DIR
from fd001_model_data import metrics
from condition_preprocessing import ConditionPreprocessor

REPO = Path(__file__).resolve().parents[2]
FEATURES = [f'sensor_{i}' for i in (2,3,4,6,7,8,9,10,11,12,13,14,15,16,17,20,21)]
WINDOW = 40


def preprocessor(dataset):
    if dataset not in ('FD002', 'FD004'):
        raise ValueError(dataset)
    return ConditionPreprocessor


def training_manifest(dataset):
    folder = REPO / '02_eda_ve_on_isleme' / 'results' / dataset.lower() / 'preprocessing'
    protocol = json.loads((folder / 'protocol.json').read_text())
    manifest = json.loads((folder / 'folds.json').read_text())
    if not (manifest['subset'] == protocol['subset'] == dataset and manifest['split'] == 'train'
            and not manifest['official_test_used'] and not protocol['official_test_used_for_fit']
            and file_digest(DEFAULT_DATA_DIR / f'train_{dataset}.txt') == protocol['source_sha256']):
        raise ValueError('Training data or fold protocol mismatch')
    excluded = {'sensor_1', 'sensor_5', 'sensor_18', 'sensor_19'}
    if [s for s in protocol['sensor_order'] if s not in excluded] != FEATURES:
        raise ValueError('Sensor order mismatch')
    return dict(folds=manifest['folds'], source_sha256=protocol['source_sha256'])


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def arrays(frame):
    xs, rows = [], []
    for unit, group in frame.groupby('unit_number'):
        values = group[FEATURES].to_numpy(np.float32)
        xs.append(np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0).transpose(0,2,1))
        for end in range(WINDOW,len(values)+1):
            rul = len(values)-end
            rows.append((unit,end,rul,min(rul,125)))
    meta = pd.DataFrame(rows,columns=['unit_number','end_cycle','raw_RUL','target'])
    return np.concatenate(xs).reshape(len(meta),-1), meta


def fit_fold(args):
    dataset, fold, root, module_name = args
    import importlib
    from sklearn.svm import SVR
    base = importlib.import_module(module_name)
    def model(params):
        if module_name == 'fd001_svr':
            return SVR(**base.FIXED, **params)
        return base.build_model(params)
    raw = load_data(subset=dataset,split='train',auto_download=False)
    ids = set(raw.unit_number)
    def split(part, population):
        tr, va = map(set,(part['training_engines'],part['validation_engines']))
        assert tr.isdisjoint(va) and tr|va == population
        training = raw[raw.unit_number.isin(tr)]
        scaler = preprocessor(dataset)().fit(training)
        return scaler, arrays(scaler.transform(training)), arrays(scaler.transform(raw[raw.unit_number.isin(va)]))
    n = fold['fold']
    folder = root/'results'/dataset.lower()/f'fold_{n}'
    folder.mkdir(parents=True,exist_ok=True)
    models = root/'models'/dataset.lower()
    models.mkdir(parents=True,exist_ok=True)
    search = []
    for inner in fold['inner_folds']:
        scaler,(x,m),(v,q) = split(inner,set(fold['training_engines']))
        save(folder/f"inner_{inner['fold']}_scaler.json",scaler.state())
        for idx,params in enumerate(base.CANDIDATES):
            reg = model(params).fit(x,m.target)
            search.append(dict(inner_fold=inner['fold'],candidate=idx,**params,**metrics(q.assign(prediction=reg.predict(v)))))
            print(dataset,n,inner['fold'],idx,flush=True)
    table = pd.DataFrame(search)
    table.to_csv(folder/'inner_search.csv',index=False)
    best = int(table.groupby('candidate').rmse.mean().idxmin())
    scaler,(x,m),(v,q) = split(fold,ids)
    reg = model(base.CANDIDATES[best]).fit(x,m.target)
    artifact = models/f'fold_{n}.joblib'
    joblib.dump(reg,artifact,compress=5)
    save(models/f'fold_{n}_scaler.json',scaler.state())
    pred = q.assign(fold=n,prediction=reg.predict(v),constant_prediction=m.target.mean())
    np.testing.assert_array_equal(pred.prediction,joblib.load(artifact).predict(v))
    pred.to_csv(folder/'predictions.csv',index=False,float_format='%.17g')
    record = dict(fold=n,selected_candidate=best,selected_parameters=base.CANDIDATES[best],
                  validation=metrics(pred),train=metrics(m.assign(prediction=reg.predict(x))),
                  model_sha256=file_digest(artifact),scaler_sha256=file_digest(models/f'fold_{n}_scaler.json'))
    save(folder/'summary.json',record)
    return record


def main(base):
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['FD002','FD004'])
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--output-root',type=Path,default=base.ROOT/'runs')
    a=p.parse_args()
    root=a.output_root.resolve()
    manifest=training_manifest(a.dataset)
    folds=manifest['folds']
    folder=root/'results'/a.dataset.lower()
    folder.mkdir(parents=True,exist_ok=True)
    config=dict(dataset=a.dataset,sensors=FEATURES,features=680,window=40,stride=1,cap=125,scaler='condition_zscore',outer_folds=folds,
                candidates=base.CANDIDATES,fixed_parameters=base.FIXED,official_test_used=False,train_sha256=manifest['source_sha256'])
    save(folder/'configuration.json',config)
    with ProcessPoolExecutor(a.jobs) as pool:
        reports=list(pool.map(fit_fold,[(a.dataset,f,root,base.__name__) for f in folds]))
    parts=[pd.read_csv(folder/f'fold_{r["fold"]}/predictions.csv',float_precision='round_trip') for r in reports]
    oof=pd.concat(parts).sort_values(['unit_number','end_cycle']).reset_index(drop=True)
    raw=load_data(subset=a.dataset,split='train',auto_download=False)
    _,expected=arrays(raw)
    pd.testing.assert_frame_equal(expected,oof[expected.columns],check_dtype=False)
    oof.to_csv(folder/'oof_predictions.csv',index=False,float_format='%.17g')
    pd.DataFrame([dict(fold=r['fold'],selected_candidate=r['selected_candidate'],**r['validation']) for r in reports]).to_csv(folder/'fold_metrics.csv',index=False)
    save(folder/'summary.json',dict(dataset=a.dataset,windows=len(oof),engines=oof.unit_number.nunique(),oof=metrics(oof),fit_count=65,official_test_used=False))
