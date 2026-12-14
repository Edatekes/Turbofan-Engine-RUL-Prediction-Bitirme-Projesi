"""Compare the four training-only EDA outputs; no test data is read."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def compare_subsets(display=print):
    SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004']
    OUT = ROOT / 'results' / 'eda_comparison'
    OUT.mkdir(parents=True, exist_ok=True)
    summaries = {s: json.loads((ROOT / 'results' / f'eda_{s.lower()}' / 'summary.json').read_text()) for s in SUBSETS}
    assert all(not v['test_data_used'] for v in summaries.values())
    fields = ['engines', 'rows', 'cycle_min', 'cycle_median', 'cycle_max', 'working_conditions_documented', 'fault_modes_documented', 'missing_cells', 'duplicate_engine_cycles']
    comparison = pd.DataFrame({s: {k: summaries[s][k] for k in fields} for s in SUBSETS}).T
    display(comparison)
    comparison.to_csv(OUT / 'subset_comparison.csv')
    sensors = [f'sensor_{i}' for i in range(1, 22)]
    profiles = {s: pd.read_csv(ROOT / 'results' / f'eda_{s.lower()}' / 'feature_profile.csv', index_col=0) for s in SUBSETS}
    unique = pd.DataFrame({s: p.loc[sensors, 'n_unique'] for s,p in profiles.items()})
    display(unique)
    unique.to_csv(OUT / 'sensor_unique_values.csv')
    for s in SUBSETS:
        print(s, 'sabit:', summaries[s]['constant_sensors'], '| iki değerli:', summaries[s]['low_cardinality_nonconstant_sensors'])
    tables = {s: pd.read_csv(ROOT / 'results' / f'eda_{s.lower()}' / 'rul_correlations.csv', index_col=0) for s in SUBSETS}
    fig, axes = plt.subplots(1, 2, figsize=(13, 10), layout='constrained')
    cm = plt.get_cmap('coolwarm').copy(); cm.set_bad('lightgrey')
    for ax, field, title in zip(axes, ['raw_spearman', 'within_condition_z_spearman'], ['Ham', 'Koşul içi z']):
        matrix = pd.DataFrame({s: tables[s][field] for s in SUBSETS}).reindex(sensors)
        matrix.to_csv(OUT / f'{field}.csv')
        im = ax.imshow(matrix, cmap=cm, vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(4), SUBSETS); ax.set_yticks(range(21), sensors); ax.set_title(title)
    fig.colorbar(im, ax=axes.ravel().tolist(), label='RUL ile Spearman', shrink=.8)
    fig.savefig(OUT / 'rul_correlation_comparison.png', dpi=150, bbox_inches='tight')
    plt.show(); plt.close()
    shares = pd.DataFrame({s: pd.read_csv(ROOT / 'results' / f'eda_{s.lower()}' / 'condition_variance_share.csv', index_col=0).iloc[:,0] for s in SUBSETS}).reindex(sensors)
    shares.to_csv(OUT / 'condition_variance_share.csv')
    display(shares)
    coverage = pd.DataFrame({s: {'paired_engine_conditions': summaries[s]['early_late_paired_engine_conditions'], 'all_engine_conditions': summaries[s]['early_late_possible_engine_conditions']} for s in SUBSETS}).T
    coverage['coverage'] = coverage.paired_engine_conditions / coverage.all_engine_conditions
    display(coverage)
    coverage.to_csv(OUT / 'early_late_pair_coverage.csv')
    label_checks = pd.DataFrame({s: summaries[s]['rul_labels']['validation'] for s in SUBSETS}).T
    assert label_checks.missing_labels.eq(0).all()
    assert label_checks.negative_labels.eq(0).all()
    assert label_checks.terminal_zero_labels.eq(label_checks.engines).all()
    assert label_checks.unit_decrease_steps.eq(label_checks.expected_unit_decrease_steps).all()
    label_checks.to_csv(OUT / 'rul_label_validation.csv')
    cap_candidates = pd.concat({s: pd.read_csv(ROOT / 'results' / f'eda_{s.lower()}' / 'rul_cap_candidates.csv') for s in SUBSETS}, names=['subset', 'row']).reset_index(level='row', drop=True)
    cap_candidates.to_csv(OUT / 'rul_cap_candidates.csv')
    display(label_checks, cap_candidates)
    cap_candidates.reset_index().pivot(index='subset', columns='cap', values='changed_row_fraction').plot.bar(figsize=(10, 4), ylim=(0, 1))
    plt.ylabel('Tavanla değişen etiketlerin satır oranı')
    plt.xlabel('Eğitim kümesi')
    plt.tight_layout()
    plt.savefig(OUT / 'rul_cap_comparison.png', dpi=150, bbox_inches='tight')
    plt.show(); plt.close()
    condition_rul = pd.concat({s: pd.read_csv(ROOT / 'results' / f'eda_{s.lower()}' / 'condition_rul_distribution.csv', index_col=0) for s in SUBSETS}, names=['subset', 'condition'])
    condition_rul.to_csv(OUT / 'condition_rul_distribution.csv')
    display(condition_rul)
    print('Tavan seçilmedi; test etiketleri okunmadı; pencere oluşturulmadı.')


if __name__ == '__main__':
    plt.switch_backend('Agg')
    compare_subsets()
