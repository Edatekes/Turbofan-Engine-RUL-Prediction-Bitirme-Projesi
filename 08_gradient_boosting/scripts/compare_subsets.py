"""Combine completed cross-validation and official-test results."""
import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def main():
    rows = []
    for name in ('FD001','FD002','FD004'):
        base = RESULTS/name.lower()
        cv = RESULTS if name == 'FD001' else base
        report = json.loads((cv/'summary.json').read_text())
        test = base/'official_test'
        verified = json.loads((test/'verification.json').read_text())
        assert verified['passed'] and verified['models'] == 5
        table = pd.read_csv(test/'summary.csv').set_index('scope')
        row = dict(dataset=name, training_motors=report['engines'], cv_windows=report['windows'],
                   outer_oof_rmse=report['oof']['rmse'], outer_oof_mae=report['oof']['mae'], test_motors=verified['motors'])
        for scope in ('official_last','stride5'):
            for k,v in table.loc[scope].items():
                row[f'{scope}_{k}'] = v
        rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(RESULTS/'dataset_comparison.csv', index=False)
    lines = ['# Gradient Boosting küme karşılaştırması', '',
             'Hatalar çevrim cinsindendir. Dış doğrulama, eğitim motorlarının bir çevrim adımlı dış tahminlerini birleştirir. Resmî test sütunları beş dış modelin ayrı skorlarının ortalamasıdır. ± işareti bu beş skorun örnek standart sapmasını gösterir.', '',
             '| Küme | Dış RMSE | Dış MAE | Test motoru | Son gözlem RMSE | Son gözlem MAE |',
             '|---|---:|---:|---:|---:|---:|']
    def fmt(value):
        return f'{value:.3f}'.replace('.', ',')
    for r in data.itertuples():
        lines.append(f'| [{r.dataset}]({r.dataset.lower()}/official_test/) | {fmt(r.outer_oof_rmse)} | {fmt(r.outer_oof_mae)} | {r.test_motors} | {fmt(r.official_last_rmse_mean)} ± {fmt(r.official_last_rmse_std)} | {fmt(r.official_last_mae_mean)} ± {fmt(r.official_last_mae_std)} |')
    lines.extend(['', 'Aynı resmî motorlar beş modelde de kullanılır. Eğitimde bütün tam pencereler, son gözlem testinde ise motor başına tek pencere değerlendirilir. [Beş çevrim aralıklı test sonuçları dahil bütün skorlar](dataset_comparison.csv).'])
    (RESULTS/'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
