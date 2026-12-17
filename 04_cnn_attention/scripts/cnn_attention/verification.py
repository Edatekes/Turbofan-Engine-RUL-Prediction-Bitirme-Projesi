"""Verify a completed CNN run without updating its parameters or source code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Existing cross-CPU float32 bounds in cycles. No relative tolerance.
METRIC_ATOL = 1e-4
PREDICTION_ATOL = 1e-3


def read(path):
    return json.loads(path.read_bytes())


def check_metrics(actual, stored):
    for key, value in actual.items():
        if not abs(value - stored[key]) < METRIC_ATOL:
            raise ValueError(f"Metric mismatch for {key}: {value} vs {stored[key]}")


def check_predictions(e, folder, raw, meta, mask, scaler, units, targets, prediction):
    frame = pd.read_csv(folder / "outer_predictions.csv")
    np.testing.assert_array_equal(frame.unit_number, units[mask])
    np.testing.assert_array_equal(frame.end_cycle, meta.end_cycle.to_numpy()[mask])
    if e.CONFIG.get("subset") in ("FD002", "FD004"):
        expected = e.attach_conditions(raw, meta.loc[mask].copy(), scaler)
        for key in (
            "condition",
            "last_step_transition",
            "window_transition_count",
            "conditions_in_window",
        ):
            np.testing.assert_array_equal(frame[key], expected[key])
    np.testing.assert_array_equal(frame.target, targets[mask])
    np.testing.assert_allclose(
        frame.prediction, prediction, rtol=0, atol=PREDICTION_ATOL, equal_nan=False
    )
    return float(np.max(np.abs(frame.prediction.to_numpy() - prediction)))


def check_history(e, folder, record, train_size, recipe):
    history = pd.read_csv(folder / "history.csv")
    assert len(history) == record["epochs_run"]
    assert history.epoch.tolist() == list(range(1, len(history) + 1))
    assert record["steps"] == len(history) * int(
        np.ceil(train_size / e.CONFIG["batch_size"])
    )
    if recipe is not None:
        assert len(history) == recipe["refit_epochs"]
        return
    early = e.EarlyStop()
    for row in history.itertuples():
        assert not early.stop
        early.observe(row.validation_rmse, row.epoch)
    assert early.best_epoch == record["best_epoch"]
    assert early.stop or len(history) == e.CONFIG["max_epochs"]
    assert abs(early.best - record["inner_rmse"]) < 1e-8


def check_files(e, folder, record):
    for name, expected in record["files"].items():
        if e.digest(folder / name) != expected:
            raise ValueError(f"Checksum mismatch: {folder / name}")


def verify_run(out, e):
    if not __debug__:
        raise RuntimeError("Run verification without -O.")
    out = Path(out)
    device = e.configure("cpu")
    raw, x, meta, folds = e.load_data()
    assert (out / "training_complete.json").is_file(), "Full training incomplete"
    multi_condition = e.CONFIG.get("subset") in ("FD002", "FD004")
    if multi_condition:
        import sys
        sys.path.append(str(Path(__file__).resolve().parents[3] / "02_eda_ve_on_isleme/src"))
        from scaler_validation import check_sensor_scalers
        from condition_preprocessing import ConditionPreprocessor
        frame = e.raw_frame(raw)
    rows, selected = e.selection(out, folds)
    assert selected == read(out / "selected_models.json")
    assert rows == read(out / "candidate_selection.json")
    units, targets = meta.unit_number.to_numpy(), meta.target.to_numpy()
    count = failures = refits = 0
    maximum = 0.0
    for seed in e.SEEDS:
        for fold in folds["folds"]:
            number = fold["fold"]
            chosen = [r for r in selected if r["seed"] == seed and r["fold"] == number]
            assert sorted(r["architecture"] for r in chosen) == sorted(e.ARCHS)
            for inner in [*fold["inner_folds"], None]:
                split = inner if inner is not None else fold
                train_ids, valid_ids = (
                    split["training_engines"],
                    split["validation_engines"],
                )
                assert set(train_ids).isdisjoint(valid_ids)
                if inner is not None:
                    assert set(train_ids) | set(valid_ids) == set(
                        fold["training_engines"]
                    )
                values, scaler = e.scale(raw, x, train_ids)
                train, valid = np.isin(units, train_ids), np.isin(units, valid_ids)
                ts = e.target_stats(targets[train], units[train])
                ts.update(
                    fitted_engines=sorted(train_ids), fitted_windows=int(train.sum())
                )
                stage = "refit" if inner is None else f"inner_{inner['fold']}"
                for item in chosen if inner is None else e.CANDIDATES:
                    candidate = {k: item[k] for k in ("id", "architecture", "lr")}
                    folder = e.base(out, seed, number, candidate) / stage
                    if (folder / "failure.json").exists():
                        failure = read(folder / "failure.json")
                        assert inner is not None and failure["reason"] in e.NUMERICAL
                        check_files(e, folder, failure)
                        failures += 1
                        continue
                    record = read(folder / "result.json")
                    check_files(e, folder, record)
                    saved = read(folder / "scaler.json")
                    if multi_condition:
                        check_sensor_scalers(saved, scaler, frame, ConditionPreprocessor.from_state)
                    else:
                        assert saved == scaler
                    assert read(folder / "target_scaler.json") == ts
                    identity = record["identity"]
                    assert (
                        identity["candidate"] == candidate and identity["seed"] == seed
                    )
                    assert identity["training_engines"] == sorted(train_ids)
                    assert identity["validation_engines"] == (
                        [] if inner is None else sorted(valid_ids)
                    )
                    check_history(
                        e,
                        folder,
                        record,
                        int(train.sum()),
                        item if inner is None else None,
                    )
                    model = e.Model(candidate["architecture"]).to(device)
                    model.load_state_dict(
                        torch.load(
                            folder / "weights.pt",
                            weights_only=True,
                            map_location=device,
                        )
                    )
                    pred = (
                        e.predict(model, values[valid], device) * ts["scale"]
                        + ts["mean"]
                    )
                    actual = e.scores(targets[valid], pred, units[valid])
                    train_pred = (
                        e.predict(model, values[train], device) * ts["scale"]
                        + ts["mean"]
                    )
                    saved = read(folder / "checkpoint_metrics.json")
                    check_metrics(
                        e.scores(targets[train], train_pred, units[train]),
                        saved["training"],
                    )
                    if inner is not None:
                        check_metrics(actual, saved["validation"])
                        assert (
                            abs(actual["engine_rmse"] - record["inner_rmse"])
                            < METRIC_ATOL
                        )
                    else:
                        error = check_predictions(
                            e, folder, raw, meta, valid, scaler, units, targets, pred
                        )
                        maximum = max(maximum, error)
                        check_metrics(actual, read(folder / "outer_metrics.json"))
                        refits += 1
                    count += 1
    assert refits == len(e.SEEDS) * len(folds["folds"]) * len(e.ARCHS)
    assert count - refits + failures == len(e.SEEDS) * sum(
        len(f["inner_folds"]) for f in folds["folds"]
    ) * len(e.CANDIDATES)
    audit = out / "repository_audit"
    e.save(
        audit / "numerical_reproduction.json",
        dict(
            max_prediction_absolute_difference=maximum,
            prediction_tolerance=PREDICTION_ATOL,
            metric_tolerance=METRIC_ATOL,
            original_results_preserved=True,
            environment=e.environment(device),
        ),
    )
    e.save(
        audit / "verification.json",
        dict(
            passed=True,
            checkpoints_reloaded=count,
            failed_inner=failures,
            refits=refits,
            sensor_and_target_scalers_recomputed=True,
            all_outer_predictions_recomputed=True,
            selection_and_earlystop_verified=True,
            official_test_used=False,
        ),
    )
