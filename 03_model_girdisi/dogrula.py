"""Dört kümenin kayıtlı iç ve dış motor bölmelerini doğrula."""
import json
from pathlib import Path

import numpy as np

from model_data import ANALYSIS, PROFILES, load_fold
from data_loader import load_data


def verify():
    summary = {}
    for subset, (sensors, _) in PROFILES.items():
        raw = load_data(subset=subset)
        life = raw.groupby("unit_number").time_in_cycles.max()
        folder = ANALYSIS / "results"
        manifest = folder / ("fd001_folds.json" if subset == "FD001" else
                             f"{subset.lower()}/preprocessing/folds.json")
        checked = 0
        for outer in json.loads(manifest.read_text())["folds"]:
            for split in [outer, *outer["inner_folds"]]:
                inner = None if split is outer else split["fold"]
                names, train, valid = load_fold(subset, outer["fold"], inner)
                assert names == [f"sensor_{i}" for i in sensors]
                for part, ids in [(train, split["training_engines"]), (valid, split["validation_engines"])]:
                    engines, ends = part["unit_number"], part["end_cycle"]
                    assert set(engines) == set(ids)
                    assert part["X"].shape == (len(ends), 40, len(sensors))
                    assert np.isfinite(part["X"]).all()
                    for unit in ids:
                        np.testing.assert_array_equal(ends[engines == unit], np.arange(40, life[unit] + 1, 5))
                    np.testing.assert_array_equal(part["y"], np.minimum(125, life.loc[engines].to_numpy() - ends))
                checked += 1
        summary[subset] = dict(sensor_ids=sensors, checked_splits=checked)
    return summary


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
