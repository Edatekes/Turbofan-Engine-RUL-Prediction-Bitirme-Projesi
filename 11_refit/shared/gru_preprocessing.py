"""FD002 train-only fit transforms and chronological, motor-local windows."""

import hashlib

import numpy as np
import pandas as pd
from data_loader import SENSOR_NAMES, SETTING_NAMES
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

U = "unit_number"
T = "time_in_cycles"
SENSORS = list(SENSOR_NAMES)
SETTINGS = list(SETTING_NAMES)


def require_chronology(df):
    if df.duplicated([U, T]).any():
        raise ValueError("Duplicate motor/cycle")
    for _, g in df.groupby(U, sort=False):
        if len(g) > 1 and not np.all(np.diff(g[T]) == 1):
            raise ValueError("Motor cycles must be consecutive and chronological")


class ConditionPreprocessor:
    """Fit on explicitly supplied training-engine rows ONLY.
    healthy_baseline: condition-specific mean AND std of first20cycles/motor.
    Constant baselines use scale1, recorded; no use of validation fallback.
    """

    def __init__(self, method="condition_zscore", healthy_cycles=20, seed=42):
        if method not in ["condition_zscore", "healthy_baseline"]:
            raise ValueError(method)
        self.method = method
        self.healthy_cycles = healthy_cycles
        self.seed = seed

    def fit(self, train):
        require_chronology(train)
        self.engines = sorted(map(int, train[U].unique()))
        self.rows = len(train)
        self.settings_scaler = StandardScaler().fit(train[SETTINGS])
        z = self.settings_scaler.transform(train[SETTINGS])
        with threadpool_limits(limits=1):
            self.kmeans = KMeans(
                n_clusters=6, n_init=10, random_state=self.seed, algorithm="lloyd"
            ).fit(z)
        raw_centers = self.settings_scaler.inverse_transform(self.kmeans.cluster_centers_)
        order = np.lexsort((raw_centers[:, 2], raw_centers[:, 1], raw_centers[:, 0]))
        self.order = order
        self.inverse = np.empty(6, dtype=int)
        self.inverse[order] = np.arange(6)
        self.centers = raw_centers[order]
        cond = self.conditions(train)
        base = (
            np.ones(len(train), bool)
            if self.method == "condition_zscore"
            else train[T].to_numpy() <= self.healthy_cycles
        )
        self.means = []
        self.scales = []
        self.variances = []
        self.counts = []
        self.constant = []
        x = train[SENSORS].to_numpy(float)
        for c in range(6):
            xx = x[(cond == c) & base]
            if len(xx) < 5:
                raise ValueError(
                    f"Condition {c}: fewer than5 baseline rows; no validation fallback"
                )
            var = xx.var(axis=0)
            sd = np.sqrt(var)
            constant = sd < 1e-8
            self.means.append(xx.mean(axis=0))
            self.variances.append(var)
            self.scales.append(np.where(constant, 1.0, sd))
            self.constant.append(constant)
            self.counts.append(len(xx))
        self.means = np.asarray(self.means)
        self.scales = np.asarray(self.scales)
        self.variances = np.asarray(self.variances)
        self.constant = np.asarray(self.constant)
        # Only diagnostic candidates, never an implicit feature-selection decision.
        self.condition_ranges = np.stack([np.ptp(x[cond == c], axis=0) for c in range(6)])
        self.constant_candidates = [
            s for j, s in enumerate(SENSORS) if np.all(self.condition_ranges[:, j] <= 1e-10)
        ]
        self.fitted_input_sha256 = hashlib.sha256(
            train[[U, T] + SETTINGS + SENSORS].to_numpy(float).tobytes()
        ).hexdigest()
        return self

    def conditions(self, frame):
        z = self.settings_scaler.transform(frame[SETTINGS])
        with threadpool_limits(limits=1):
            labels = self.kmeans.predict(z)
        return self.inverse[labels]

    def transform(self, frame):
        require_chronology(frame)
        cond = self.conditions(frame)
        result = frame.copy()
        result["condition"] = cond
        result[SENSORS] = (frame[SENSORS].to_numpy() - self.means[cond]) / self.scales[cond]
        if not np.isfinite(result[SENSORS].to_numpy()).all():
            raise ValueError("Nonfinite transform")
        return result

    def distance(self, frame):
        z = self.settings_scaler.transform(frame[SETTINGS])
        with threadpool_limits(limits=1):
            return self.kmeans.transform(z).min(axis=1)

    def state(self):
        return dict(
            method=self.method,
            healthy_cycles=self.healthy_cycles,
            seed=self.seed,
            n_init=10,
            fitted_engines=self.engines,
            fitted_rows=self.rows,
            fitted_input_sha256=self.fitted_input_sha256,
            settings_mean=self.settings_scaler.mean_.tolist(),
            settings_scale=self.settings_scaler.scale_.tolist(),
            settings_var=self.settings_scaler.var_.tolist(),
            centers_raw=self.centers.tolist(),
            centers_standardized=self.kmeans.cluster_centers_[self.order].tolist(),
            condition_label_order="lexicographic ascending raw operating-setting centroids, per fit",
            baseline_counts=self.counts,
            mean=self.means.tolist(),
            scale=self.scales.tolist(),
            variance=self.variances.tolist(),
            constant_baseline=self.constant.tolist(),
            zero_scale_policy="std<1e-8 -> scale1; flagged; no validation fallback",
            constant_within_every_condition_candidates=self.constant_candidates,
            condition_ranges=self.condition_ranges.tolist(),
            sensor_order=SENSORS,
        )

    @classmethod
    def from_state(cls, state):
        """Pure numeric restore; no fitting on inference inputs."""
        obj = cls(state["method"], state["healthy_cycles"], state["seed"])
        obj.engines = state["fitted_engines"]
        obj.rows = state["fitted_rows"]
        obj.fitted_input_sha256 = state["fitted_input_sha256"]
        obj.settings_scaler = StandardScaler()
        obj.settings_scaler.mean_ = np.array(state["settings_mean"])
        obj.settings_scaler.scale_ = np.array(state["settings_scale"])
        obj.settings_scaler.var_ = np.array(state["settings_var"])
        obj.settings_scaler.n_features_in_ = 3
        obj.settings_scaler.feature_names_in_ = np.array(SETTINGS, object)
        obj.settings_scaler.n_samples_seen_ = obj.rows
        obj.kmeans = KMeans(n_clusters=6, n_init=10, random_state=obj.seed)
        obj.kmeans.cluster_centers_ = np.array(state["centers_standardized"])
        obj.kmeans.n_features_in_ = 3
        obj.kmeans._n_threads = 1
        obj.order = np.arange(6)
        obj.inverse = np.arange(6)
        obj.centers = np.array(state["centers_raw"])
        for name, key in [
            ("means", "mean"),
            ("scales", "scale"),
            ("variances", "variance"),
            ("constant", "constant_baseline"),
            ("condition_ranges", "condition_ranges"),
        ]:
            setattr(obj, name, np.array(state[key]))
        obj.counts = state["baseline_counts"]
        obj.constant_candidates = state["constant_within_every_condition_candidates"]
        return obj


def windows(frame, sensors=None, stride=5, window=40, endpoint_only=False):
    """Never group by condition. No padding or joined nonconsecutive cycles.
    endpoint_only is for the separate official final-observation benchmark.
    """
    sensors = SENSORS if sensors is None else list(sensors)
    if not sensors or not set(sensors) <= set(SENSORS) or len(set(sensors)) != len(sensors):
        raise ValueError("Sensor columns only")
    if stride < 1 or window < 1:
        raise ValueError("Invalid window/stride")
    require_chronology(frame)
    xx = []
    rows = []
    short = []
    for unit, g in frame.groupby(U, sort=True):
        if len(g) < window:
            short.append(
                dict(
                    unit_number=int(unit),
                    observed_cycles=len(g),
                    reason="history_shorter_than_window",
                )
            )
            continue
        ends = [len(g)] if endpoint_only else range(window, len(g) + 1, stride)
        for end in ends:
            segment = g.iloc[end - window : end]
            last = segment.iloc[-1]
            assert np.all(np.diff(segment[T]) == 1)
            xx.append(segment[sensors].to_numpy(np.float32))
            row = dict(
                unit_number=int(unit), start_cycle=int(segment[T].iloc[0]), end_cycle=int(last[T])
            )
            if "RUL_raw" in g:
                row.update(RUL_raw=int(last.RUL_raw), target=int(last.RUL_125))
            rows.append(row)
    x = np.stack(xx) if xx else np.empty((0, window, len(sensors)), np.float32)
    return x, pd.DataFrame(rows), pd.DataFrame(short, columns=[U, "observed_cycles", "reason"])
