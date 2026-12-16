"""Compare matching outer models after the fourth task, without fitting."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "09_surekli_ogrenme"))
from local_reports import local_reports

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / '09_surekli_ogrenme/03_resmi_test'


def main():
    keys = ['method', 'fold', 'seed', 'stage', 'task']
    scores = ['rmse', 'mae', 'forgetting_rmse']

    def load(folder):
        frame = pd.read_csv(folder / 'chain_scores_and_forgetting.csv')
        return frame[frame.scope == 'official_last'].set_index(keys, verify_integrity=True).sort_index()

    reports = local_reports(HERE)
    new = load(reports)
    old = load(local_reports(REFERENCE)).loc[new.index]
    assert len(new) == 750
    np.testing.assert_array_equal(new[['motors', 'windows']], old[['motors', 'windows']])
    stage = new.index.get_level_values('stage')
    np.testing.assert_allclose(new.loc[stage == 1, scores], old.loc[stage == 1, scores], atol=1e-7, rtol=0)
    paired = pd.concat({'fixed': old[scores], 'task': new[scores], 'change': new[scores] - old[scores]}, axis=1)
    paired.columns = ['_'.join(c) for c in paired.columns]
    paired.to_csv(reports / 'paired_scores.csv')
    final = paired.loc[stage == 4].groupby(level=['method', 'task']).mean()
    assert len(final) == 12
    lines = ['# Sensör normalizasyonunun karşılaştırması', '',
             'Dördüncü görevden sonra her resmî test motorunun son gözlemi değerlendirilir. Aynı yöntem, dış bölme ve tohumla eşleştirilen 25 zincirin ortalaması verilir. Değişim, göreve özgü ölçekleme sonucundan sabit FD001 sonucunun çıkarılmasıyla hesaplanır. Negatif değişim daha düşük hata demektir. Tüm değerler çevrim cinsindendir.', '',
             '| Yöntem | Küme | Sabit RMSE | Yeni RMSE | RMSE değişimi | Sabit MAE | Yeni MAE |',
             '|---|---|---:|---:|---:|---:|---:|']
    for (method, t), row in final.iterrows():
        lines.append(f'| {method[:4]} | FD00{t} | {row.fixed_rmse:.3f} | {row.task_rmse:.3f} | {row.change_rmse:+.3f} | {row.fixed_mae:.3f} | {row.task_mae:.3f} |')
    lines.extend(['', '## Önceki görevlerde unutma', '',
                  'Her zincirde önceki en iyi RMSE’ye göre artışın pozitif kısmı alınır. FD004 son görev olduğu için sonraki bir aşaması yoktur.', '',
                  '| Yöntem | Küme | Sabit | Göreve özgü | Değişim |', '|---|---|---:|---:|---:|'])
    for (method, t), row in final.iterrows():
        if t < 4:
            lines.append(f'| {method[:4]} | FD00{t} | {row.fixed_forgetting_rmse:.3f} | {row.task_forgetting_rmse:.3f} | {row.change_forgetting_rmse:+.3f} |')
    lines.extend(['', '[Eşleşen zincirler](paired_scores.csv) · [Sabit dönüşüm raporu](../../../../09_surekli_ogrenme/03_resmi_test/runs/local_reports/REPORT.md) · [Göreve özgü dönüşüm raporu](REPORT.md)'])
    (reports / 'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
