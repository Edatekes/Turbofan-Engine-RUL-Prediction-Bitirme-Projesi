"""Compare local runs only, preserving the submitted results and earlier reports."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from verify_official import ROOT, check_output, test_hashes
from official_test import SEEDS, digest, paths


def validation(base):
    report = json.loads((base / 'summary.json').read_text())['metrics']
    frame = pd.read_csv(base / 'oof_predictions.csv')
    if set(frame.seed) != set(SEEDS):
        raise ValueError(f'Incomplete seeds in {base}')
    errors = frame.prediction - frame.target
    grouped = [frame.seed, frame.unit_number]
    rmse = np.sqrt(errors.pow(2).groupby(grouped).mean().groupby(level=0).mean()).mean()
    mae = errors.abs().groupby(grouped).mean().groupby(level=0).mean().mean()
    np.testing.assert_allclose([rmse, mae], [report['engine_rmse']['mean'], report['engine_mae']['mean']])
    return dict(training_motors=frame.unit_number.nunique(), cv_windows=len(frame) // len(SEEDS),
                outer_oof_rmse=rmse, outer_oof_mae=mae)


def check_models(base, models):
    for record in models:
        for key in ('weights', 'scaler'):
            if digest(base / record[key]) != record[key + '_sha256']:
                raise ValueError(f'Changed {key} in {base}')


RUNS = paths.result_dir('')


def main():
    rows = []
    for name in ('FD001', 'FD002', 'FD004'):
        base = RUNS / name.lower()
        check_output(base)
        test = base / 'official_test'
        verified = json.loads((test / 'verification.json').read_text())
        if (not verified['passed'] or verified.get('dataset') != name
                or verified.get('outer_models') != 25 or verified.get('test_sha256') != test_hashes(test)):
            raise ValueError(f'Run python scripts/verify_official.py {name} before comparison')
        check_models(base, json.loads((test / 'provenance.json').read_text())['models'])
        table = pd.read_csv(test / 'summary.csv').set_index('scope')
        row = dict(dataset=name, test_motors=verified['motors'], **validation(base))
        for scope in ('official_last', 'stride5'):
            for key, value in table.loc[scope].items():
                row[f'{scope}_{key}'] = value
        rows.append(row)
    data = pd.DataFrame(rows)
    parent = RUNS / 'local_reports'
    check_output(parent)
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')
    output = Path(mkdtemp(prefix=prefix, dir=parent))
    data.to_csv(output / 'dataset_comparison.csv', index=False)
    lines = ['# GRU yerel küme karşılaştırması', '',
             'Hatalar çevrim cinsindendir. Dış doğrulamada motorlar eşit ağırlıklıdır. FD001 için pencere adımı 1, FD002 ve FD004 için 5’tir. Resmî testte önce her tohumun beş dış model skoru ortalanır. Tabloda beş tohumun ortalaması ve örnek standart sapması gösterilir.', '',
             '| Küme | Dış RMSE | Dış MAE | Test motoru | Son gözlem RMSE | Son gözlem MAE |',
             '|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return f'{value:.3f}'.replace('.', ',')
    for r in data.itertuples():
        lines.append(f'| [{r.dataset}](../../{r.dataset.lower()}/official_test/) | {fmt(r.outer_oof_rmse)} | {fmt(r.outer_oof_mae)} | {r.test_motors} | {fmt(r.official_last_rmse_mean)} ± {fmt(r.official_last_rmse_std)} | {fmt(r.official_last_mae_mean)} ± {fmt(r.official_last_mae_std)} |')
    lines.extend(['', 'Aynı resmî motorlar 25 modelde de kullanılır. Son gözlem testinde motor başına tek pencere değerlendirilir. [Beş çevrim aralıklı test sonuçları dahil bütün skorlar](dataset_comparison.csv).'])
    (output / 'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(output / 'COMPARISON.md')


if __name__ == '__main__':
    main()
