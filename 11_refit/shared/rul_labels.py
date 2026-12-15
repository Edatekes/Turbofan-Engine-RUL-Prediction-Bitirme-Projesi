"""Create per-cycle, uncapped labels from run-to-failure TRAIN files only.

No windows, splits, model preprocessing, test files or official test labels are used.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["unit_number", "time_in_cycles"]
SCHEMA = KEYS + ["RUL"]


def _validate_cycles(frame):
    if frame.empty or not all(k in frame for k in KEYS):
        raise ValueError("Nonempty engine and cycle columns are required.")
    for key in KEYS:
        values = frame[key].to_numpy(dtype=np.float64)
        if (
            not np.isfinite(values).all()
            or (values < 1).any()
            or (values >= 2**63).any()
            or not np.equal(values, np.floor(values)).all()
        ):
            raise ValueError(f"{key} must contain finite positive integers.")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate engine/cycle pairs.")
    if (
        not frame[KEYS]
        .reset_index(drop=True)
        .equals(frame.sort_values(KEYS)[KEYS].reset_index(drop=True))
    ):
        raise ValueError("Engine/cycle rows must already be sorted.")
    for _, group in frame.groupby("unit_number", sort=False):
        if not np.array_equal(group.time_in_cycles.to_numpy(), np.arange(1, len(group) + 1)):
            raise ValueError("Cycles must start at one and be consecutive for each engine.")


def validate_train_rul(frame):
    """Reject incorrect labels rather than silently repairing or capping them."""
    _validate_cycles(frame)
    if "RUL" not in frame:
        raise ValueError("RUL column is missing.")
    expected = frame.groupby("unit_number").time_in_cycles.transform("max") - frame.time_in_cycles
    if not np.array_equal(frame.RUL.to_numpy(), expected.to_numpy()):
        raise ValueError("RUL must equal the engine final cycle minus the current cycle.")
    return {
        "rows": len(frame),
        "engines": int(frame.unit_number.nunique()),
        "missing_labels": int(frame.RUL.isna().sum()),
        "negative_labels": int(frame.RUL.lt(0).sum()),
        "terminal_zero_labels": int(frame.groupby("unit_number").tail(1).RUL.eq(0).sum()),
        "unit_decrease_steps": int(frame.groupby("unit_number").RUL.diff().eq(-1).sum()),
        "expected_unit_decrease_steps": len(frame) - int(frame.unit_number.nunique()),
        "rul_min": int(frame.RUL.min()),
        "rul_max": int(frame.RUL.max()),
    }


def add_train_rul(frame):
    """Return a copy with raw RUL. Caller must supply run-to-failure training data."""
    _validate_cycles(frame)
    result = frame.copy()
    expected = result.groupby("unit_number").time_in_cycles.transform("max") - result.time_in_cycles
    if "RUL" in result and not np.array_equal(result.RUL.to_numpy(), expected.to_numpy()):
        raise ValueError("Existing RUL differs; it was not overwritten.")
    result["RUL"] = expected.astype(np.int64)
    validate_train_rul(result)
    return result


def capped_rul(raw, cap):
    """Diagnostic alternative target; never replace the saved raw RUL."""
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap <= 0:
        raise ValueError("cap must be a positive integer.")
    if raw.empty or not np.isfinite(raw.to_numpy()).all() or raw.lt(0).any():
        raise ValueError("Raw RUL must be nonempty, finite and nonnegative.")
    return raw.clip(upper=int(cap))
