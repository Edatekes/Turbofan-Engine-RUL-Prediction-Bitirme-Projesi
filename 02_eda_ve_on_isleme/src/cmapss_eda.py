"""Training-only C-MAPSS EDA. Condition adjustments are descriptive, not fitted model preprocessing."""
from pathlib import Path
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
from rul_labels import loader, add_train_rul, prepare_training_labels, capped_rul, validate_train_rul
METADATA = {'FD001': (1, 1), 'FD002': (6, 1), 'FD003': (1, 2), 'FD004': (6, 2)}
SENSORS = loader.SENSOR_NAMES
SETTINGS = loader.SETTING_NAMES


def load_training(subset, data_dir=None):
    if subset not in METADATA:
        raise ValueError(f'Unknown subset: {subset}')
    data_dir = Path(data_dir) if data_dir else loader.DEFAULT_DATA_DIR
    frame = add_train_rul(loader.load_data(data_dir, subset, split="train", auto_download=False))
    lifetime = frame.groupby('unit_number').time_in_cycles.transform('max')
    frame['relative_age'] = frame.time_in_cycles / lifetime
    return frame


def assign_conditions(frame, count):
    """Infer local regimes from the three settings only; labels ordered by setting centers."""
    if count == 1:
        return pd.Series(0, index=frame.index, name='condition'), frame[SETTINGS].mean().to_frame().T, None
    scaler = StandardScaler()
    settings = scaler.fit_transform(frame[SETTINGS])
    with threadpool_limits(limits=2):
        model = KMeans(n_clusters=count, random_state=42, n_init=10).fit(settings)
        score = silhouette_score(settings, model.labels_, sample_size=min(3000, len(frame)), random_state=42)
    centers = scaler.inverse_transform(model.cluster_centers_)
    order = sorted(range(count), key=lambda i: tuple(centers[i]))
    mapping = {old: new for new, old in enumerate(order)}
    labels = pd.Series([mapping[x] for x in model.labels_], index=frame.index, name='condition')
    return labels, pd.DataFrame(centers[order], columns=SETTINGS), float(score)


def within_condition_z(frame, labels):
    """EDA-only centering/scaling; constant or numerically constant groups become NaN."""
    grouped = frame[SENSORS].groupby(labels)
    mean = grouped.transform('mean')
    std = grouped.transform('std')
    tolerance = np.maximum(mean.abs(), 1.0) * 1e-12
    return (frame[SENSORS] - mean) / std.where(std > tolerance)


class EDA:
    def __init__(self, subset):
        self.subset = subset
        self.out = ROOT / 'results' / f'eda_{subset.lower()}'
        self.out.mkdir(parents=True, exist_ok=True)
        self.frame = load_training(subset)
        self.conditions, self.centers, self.silhouette = assign_conditions(self.frame, METADATA[subset][0])
        self.z = within_condition_z(self.frame, self.conditions)
        self.figures = []
        self.summary = {
            'subset': subset, 'rows': len(self.frame), 'engines': int(self.frame.unit_number.nunique()),
            'working_conditions_documented': METADATA[subset][0], 'fault_modes_documented': METADATA[subset][1],
            'train_sha256': loader.file_digest(loader.DEFAULT_DATA_DIR / f'train_{subset}.txt'),
            'test_data_used': False, 'python': platform.python_version(),
        }

    def savefig(self, name):
        plt.tight_layout()
        plt.savefig(self.out / f'{name}.png', dpi=140, bbox_inches='tight')
        self.figures.append(name)
        plt.show()
        plt.close()

    def profile(self):
        f = self.frame
        profile = f[SETTINGS + SENSORS].describe().T
        profile['n_unique'] = f[profile.index].nunique()
        profile['range'] = profile['max'] - profile['min']
        profile.to_csv(self.out / 'feature_profile.csv')
        # No universal variance threshold: physical units differ.
        self.summary.update({
            'missing_cells': int(f[loader.COLUMN_NAMES].isna().sum().sum()),
            'duplicate_engine_cycles': int(f.duplicated(loader.INDEX_NAMES).sum()),
            'constant_sensors': [s for s in SENSORS if profile.loc[s, 'n_unique'] == 1],
            'low_cardinality_nonconstant_sensors': [s for s in SENSORS if 1 < profile.loc[s, 'n_unique'] <= 2],
        })
        return profile

    def lifetimes(self):
        lengths = self.frame.groupby('unit_number').time_in_cycles.max()
        self.summary.update({'cycle_min': int(lengths.min()), 'cycle_median': float(lengths.median()), 'cycle_max': int(lengths.max())})
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].hist(lengths, bins=25); ax[0].set(xlabel='Motor ömrü (çevrim)', ylabel='Motor sayısı')
        ax[1].hist(self.frame.RUL, bins=35); ax[1].set(xlabel='RUL (çevrim)', ylabel='Satır sayısı')
        self.savefig('02_lifetime_rul')
        windows = pd.DataFrame([{'window': w, 'eligible_engines': int((lengths >= w).sum()),
                                 'training_windows': int((lengths - w + 1).clip(lower=0).sum())} for w in (20, 30, 40, 45, 50, 100)])
        windows.to_csv(self.out / 'window_availability.csv', index=False)
        return lengths.describe().to_frame('lifetime'), windows

    def condition_analysis(self):
        f, labels = self.frame, self.conditions
        centers = self.centers.copy()
        centers.index.name = 'condition'
        centers['rows'] = labels.value_counts().reindex(centers.index)
        centers['engines'] = f.groupby(labels).unit_number.nunique()
        centers.to_csv(self.out / 'condition_centers.csv')
        counts = pd.crosstab(f.unit_number, labels)
        counts.to_csv(self.out / 'condition_engine_counts.csv')
        within = f[SENSORS].groupby(labels).agg(['nunique', 'std', 'min', 'max'])
        within.to_csv(self.out / 'within_condition_profile.csv')
        variances = f[SENSORS].var()
        residual = f[SENSORS] - f[SENSORS].groupby(labels).transform('mean')
        # 1 - within-group sum of squares / total sum of squares, not causal variance attribution.
        total_ss = ((f[SENSORS] - f[SENSORS].mean()) ** 2).sum()
        within_ss = (residual ** 2).sum()
        share = (1 - within_ss / total_ss.where(variances > (f[SENSORS].abs().mean().clip(lower=1) * 1e-12)**2)).clip(0, 1)
        share.name = 'setting_group_mean_variance_share'
        share.to_csv(self.out / 'condition_variance_share.csv')
        self.summary.update({'condition_silhouette': self.silhouette,
                             'condition_row_counts': {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
                             'sensors_with_over_50pct_between_condition_variance': share[share > .5].index.tolist()})
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        # Deterministic sample for rendering only; statistics use all rows.
        sample = f.sample(n=min(5000, len(f)), random_state=42)
        ax[0].scatter(sample.op_setting_1, sample.op_setting_2, c=labels.loc[sample.index], cmap='tab10', s=5, alpha=.5)
        ax[0].set(xlabel='Çalışma ayarı 1', ylabel='Çalışma ayarı 2', title='Ayarlarla belirlenen koşullar (örneklem)')
        share.dropna().plot.bar(ax=ax[1]); ax[1].set(ylabel='Koşul ortalamaları arası varyans payı', ylim=(0, 1))
        self.savefig('06_conditions')
        return centers, within, share.to_frame()

    def correlations(self):
        f = self.frame
        raw = f[SENSORS].corrwith(f.RUL, method='spearman')
        adjusted = self.z.corrwith(f.RUL, method='spearman')
        correlations = pd.DataFrame({'raw_spearman': raw, 'within_condition_z_spearman': adjusted})
        correlations.to_csv(self.out / 'rul_correlations.csv')
        per_condition = pd.DataFrame({int(k): g[SENSORS].corrwith(g.RUL, method='spearman') for k, g in f.groupby(self.conditions)})
        per_condition.to_csv(self.out / 'condition_rul_correlations.csv')
        fig, ax = plt.subplots(figsize=(12, 5))
        correlations.plot.bar(ax=ax); ax.set(ylabel='RUL ile Spearman korelasyonu', ylim=(-1, 1))
        self.savefig('07_condition_correlations')
        variable = [s for s in SENSORS if f[s].nunique() > 1]
        corr = f[variable + ['RUL']].corr(method='spearman')
        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
        ax.set_yticks(range(len(corr)), corr.index)
        fig.colorbar(im, ax=ax, label='Ham Spearman')
        self.savefig('04_correlations')
        self.summary['strongest_absolute_raw_RUL_spearman'] = raw.dropna().reindex(raw.dropna().abs().sort_values(ascending=False).index).head(5).to_dict()
        return correlations, per_condition

    def trajectories(self):
        f = self.frame
        lengths = f.groupby('unit_number').time_in_cycles.max()
        units = list(dict.fromkeys([int(lengths.idxmin()), int((lengths-lengths.median()).abs().idxmin()), int(lengths.idxmax())]))
        # For six conditions, show raw versus condition-standardized signals on the SAME example engine.
        if METADATA[self.subset][0] > 1:
            unit = units[1]
            idx = f.index[f.unit_number.eq(unit)]
            fig, axes = plt.subplots(4, 2, figsize=(14, 12))
            for i, sensor in enumerate(['sensor_2', 'sensor_4', 'sensor_11', 'sensor_12']):
                axes[i, 0].scatter(f.loc[idx, 'time_in_cycles'], f.loc[idx, sensor], c=self.conditions.loc[idx], cmap='tab10', s=9)
                axes[i, 0].set(title=f'{sensor}: ham, motor {unit}', xlabel='Çevrim')
                axes[i, 1].scatter(f.loc[idx, 'time_in_cycles'], self.z.loc[idx, sensor], c=self.conditions.loc[idx], cmap='tab10', s=9)
                axes[i, 1].set(title=f'{sensor}: koşul içi z, motor {unit}', xlabel='Çevrim')
            self.savefig('08_condition_trajectories')
        fig, axes = plt.subplots(7, 3, figsize=(15, 21))
        values = self.z if METADATA[self.subset][0] > 1 else f[SENSORS]
        for sensor, ax in zip(SENSORS, axes.flat):
            for unit in units:
                idx = f.index[f.unit_number.eq(unit)]
                ax.plot(f.loc[idx, 'time_in_cycles'], values.loc[idx, sensor].rolling(10, min_periods=1).mean(), label=f'Motor {unit}')
            ax.set(title=sensor, xlabel='Çevrim'); ax.legend(fontsize=6)
        self.savefig('03_sensor_trajectories')
        # Per-engine distribution; do not infer fault-mode labels from this.
        engine_corr = pd.DataFrame({int(unit): values.loc[g.index].corrwith(g.RUL, method='spearman') for unit, g in f.groupby('unit_number')}).T
        engine_corr.to_csv(self.out / 'engine_rul_correlations.csv', index_label='engine')
        valid = engine_corr.dropna(axis=1, how='all')
        if not valid.empty:
            valid.boxplot(rot=90, figsize=(12, 5)); plt.ylim(-1, 1); plt.ylabel('Motor içi RUL Spearman')
            self.savefig('09_engine_heterogeneity')
        return engine_corr.describe().T

    def early_late(self):
        f = self.frame.copy()
        f['condition'] = self.conditions
        early = f.loc[f.relative_age.le(.2)].groupby(['unit_number', 'condition'])[SENSORS].mean()
        late = f.loc[f.relative_age.gt(.8)].groupby(['unit_number', 'condition'])[SENSORS].mean()
        paired = early.index.intersection(late.index)
        # Only compare the same engine AND same condition in both periods.
        delta = late.loc[paired] - early.loc[paired]
        delta.to_csv(self.out / 'paired_early_late_change.csv')
        paired_count = pd.Series({s: int(delta[s].notna().sum()) for s in SENSORS})
        result = pd.DataFrame({'paired_engine_conditions': paired_count, 'median_raw_change': delta.median(),
                               'positive_change_fraction': delta.gt(0).sum() / paired_count.where(paired_count > 0)})
        result.to_csv(self.out / 'paired_early_late_summary.csv')
        self.summary['early_late_paired_engine_conditions'] = len(paired)
        self.summary['early_late_possible_engine_conditions'] = int(f.groupby(['unit_number', 'condition']).ngroups)
        return result

    def label_analysis(self, caps=(100, 125, 150)):
        """Save raw per-cycle labels; inspect caps without selecting a training target."""
        labels, manifest = prepare_training_labels(self.subset)
        pd.testing.assert_frame_equal(labels.reset_index(drop=True), self.frame[['unit_number', 'time_in_cycles', 'RUL']].reset_index(drop=True))
        checks = validate_train_rul(labels)
        pd.DataFrame([checks]).to_csv(self.out / 'rul_label_validation.csv', index=False)
        raw = labels.RUL
        cap_rows = []
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        bins = np.arange(0, int(raw.max()) + 11, 10)
        axes[0].hist(raw, bins=bins, histtype='step', linewidth=2, label='Ham RUL')
        for cap in caps:
            candidate = capped_rul(raw, cap)
            changed = raw.gt(cap)
            plateau = raw.ge(cap)
            cap_rows.append({
                'cap': cap, 'rows': len(raw), 'changed_rows': int(changed.sum()),
                'changed_row_fraction': float(changed.mean()),
                'plateau_rows': int(plateau.sum()), 'plateau_row_fraction': float(plateau.mean()),
                'engines_with_changed_labels': int(labels.loc[changed, 'unit_number'].nunique()),
                'raw_mean': float(raw.mean()), 'capped_mean': float(candidate.mean()),
                'mean_reduction': float((raw-candidate).mean()),
                'engine_balanced_changed_fraction': float(changed.groupby(labels.unit_number).mean().mean()),
            })
            axes[0].hist(candidate, bins=bins, histtype='step', label=f'Tavan {cap}')
        axes[0].set(xlabel='RUL (çevrim)', ylabel='Satır sayısı'); axes[0].legend()
        longest = self.frame.groupby('unit_number').time_in_cycles.max().idxmax()
        example = self.frame.loc[self.frame.unit_number.eq(longest)]
        axes[1].plot(example.time_in_cycles, example.RUL, label='Ham RUL', linewidth=2)
        for cap in caps:
            axes[1].plot(example.time_in_cycles, capped_rul(example.RUL, cap), label=f'Tavan {cap}')
        axes[1].set(xlabel='Çevrim', ylabel='Hedef RUL', title=f'Örnek motor {longest}'); axes[1].legend()
        self.savefig('10_rul_cap_candidates')
        cap_table = pd.DataFrame(cap_rows)
        cap_table.to_csv(self.out / 'rul_cap_candidates.csv', index=False)
        condition_table = self.frame.groupby(self.conditions).RUL.agg(
            rows='size', min='min', median='median', mean='mean', max='max',
            p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9))
        condition_table.to_csv(self.out / 'condition_rul_distribution.csv')
        fig, ax = plt.subplots(figsize=(10, 4))
        for condition, group in self.frame.groupby(self.conditions):
            values = np.sort(group.RUL.to_numpy())
            ax.plot(values, np.arange(1, len(values)+1)/len(values), label=f'Koşul {condition}')
        ax.set(xlabel='Ham RUL (çevrim)', ylabel='Kümülatif satır oranı', title='Koşullara göre RUL dağılımı (ECDF)')
        ax.legend()
        self.savefig('11_condition_rul_distribution')
        # Row-normalized distributions distinguish unequal condition counts from age mix.
        bands = pd.cut(self.frame.RUL, bins=[-1, 25, 50, 100, 150, np.inf],
                       labels=['0–25', '26–50', '51–100', '101–150', '151+'])
        band_counts = pd.crosstab(self.conditions, bands, dropna=False)
        band_shares = band_counts.div(band_counts.sum(axis=1), axis=0)
        band_counts.to_csv(self.out / 'condition_rul_band_counts.csv')
        band_shares.to_csv(self.out / 'condition_rul_band_shares.csv')
        self.summary['rul_labels'] = {
            'validation': checks, 'output_file': manifest['output_file'],
            'output_sha256': manifest['output_sha256'], 'capped': False, 'windows_created': False,
            'candidate_caps': list(caps), 'selected_cap': None,
        }
        return pd.DataFrame([checks]), cap_table, condition_table, band_shares

    def finish(self):
        self.summary['figures'] = self.figures
        (self.out / 'summary.json').write_text(json.dumps(self.summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        return self.summary


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset', choices=(*METADATA, 'all'), default='all')
    args = parser.parse_args(argv)
    plt.switch_backend('Agg')
    for subset in METADATA if args.subset == 'all' else [args.subset]:
        eda = EDA(subset)
        for method in ('profile', 'lifetimes', 'condition_analysis', 'correlations',
                       'trajectories', 'early_late', 'label_analysis'):
            getattr(eda, method)()
        print(json.dumps(eda.finish(), ensure_ascii=False, indent=2))
    if args.subset == 'all':
        from eda_comparison import compare_subsets
        compare_subsets()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
