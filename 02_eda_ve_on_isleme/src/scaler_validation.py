"""Compare independently computed scalers without relaxing file integrity checks."""

import numpy as np


def check_condition_scalers(saved, expected, labels):
    """Allow only floating-point noise in the six ordered K-Means centers."""
    keys = ("centers_raw", "centers_standardized") if "centers_raw" in expected else (
        "raw_centers", "centers"
    )
    left, right = saved.copy(), expected.copy()
    changed = False
    for key in keys:
        a, b = np.asarray(left.pop(key)), np.asarray(right.pop(key))
        if a.shape != (6, 3) or b.shape != (6, 3):
            raise ValueError(f"Invalid center dimensions for {key}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Non-finite centers in {key}")
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12, equal_nan=False,
                                   strict=True, err_msg=key)
        changed |= not np.array_equal(a, b)
    if left != right:
        fields = [k for k in left.keys() | right.keys()
                  if k not in left or k not in right or left[k] != right[k]]
        raise ValueError(f"Scaler fields differ: {sorted(fields)}")
    # Identical states give identical assignments without recomputing the labels.
    if changed:
        np.testing.assert_array_equal(labels(saved), labels(expected),
                                      err_msg="Operating condition assignments differ")


def check_sensor_scalers(saved, expected, frame, restore):
    """Use the experiment's own prediction rule on the same observations."""
    check_condition_scalers(saved, expected, lambda state: restore(state).conditions(frame))
