"""Compare local runs only, preserving the submitted results and earlier reports."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from verify_official import ROOT, check_output, test_hashes
from official_test import file_digest, metrics


RUNS = ROOT / 'runs'


def validation(base):
    folder = RUNS / 'results'
    if base.name != 'fd001':
        folder /= base.name
    report = json.loads((folder / 'summary.json').read_text())
    oof = pd.read_csv(folder / 'oof_predictions.csv', float_precision='round_trip')
    if (len(oof) != report['windows'] or oof.unit_number.nunique() != report['engines']
            or metrics(oof) != report['oof']):
        raise ValueError(f'Inconsistent validation records in {folder}')
    return dict(training_motors=report['engines'], cv_windows=report['windows'],
                outer_oof_rmse=report['oof']['rmse'], outer_oof_mae=report['oof']['mae'])


def check_models(base, models):
    folder = RUNS / 'models'
    if base.name != 'fd001':
        folder /= base.name
    for record in models:
        stem = f"fold_{record['fold']}"
        if file_digest(folder / f'{stem}.joblib') != record['sha256']:
            raise ValueError(f'Changed model in {folder}')
        if base.name != 'fd001' and file_digest(folder / f'{stem}_scaler.json') != record['scaler_sha256']:
            raise ValueError(f'Changed scaler in {folder}')


def main():
    rows = []
    for name in ('FD001', 'FD002', 'FD004'):
        base = RUNS / name.lower()
        check_output(base)
        test = base / 'official_test'
        verified = json.loads((test / 'verification.json').read_text())
        if (not verified['passed'] or verified.get('dataset') != name
                or verified.get('models') != 5 or verified.get('test_sha256') != test_hashes(test)):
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
    lines = ['# Gradient Boosting yerel küme karşılaştırması', '',
             'Hatalar çevrim cinsindendir. Dış doğrulama, eğitim motorlarının bir çevrim adımlı dış tahminlerini birleştirir. Resmî test sütunları beş dış modelin ayrı skorlarının ortalamasıdır. ± işareti bu beş skorun örnek standart sapmasını gösterir.', '',
             '| Küme | Dış RMSE | Dış MAE | Test motoru | Son gözlem RMSE | Son gözlem MAE |',
             '|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return f'{value:.3f}'.replace('.', ',')
    for r in data.itertuples():
        lines.append(f'| [{r.dataset}](../../{r.dataset.lower()}/official_test/) | {fmt(r.outer_oof_rmse)} | {fmt(r.outer_oof_mae)} | {r.test_motors} | {fmt(r.official_last_rmse_mean)} ± {fmt(r.official_last_rmse_std)} | {fmt(r.official_last_mae_mean)} ± {fmt(r.official_last_mae_std)} |')
    lines.extend(['', 'Aynı resmî motorlar beş modelde de kullanılır. Eğitimde bütün tam pencereler, son gözlem testinde ise motor başına tek pencere değerlendirilir. [Beş çevrim aralıklı test sonuçları dahil bütün skorlar](dataset_comparison.csv).'])
    (output / 'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(output / 'COMPARISON.md')


if __name__ == '__main__':
    main()
