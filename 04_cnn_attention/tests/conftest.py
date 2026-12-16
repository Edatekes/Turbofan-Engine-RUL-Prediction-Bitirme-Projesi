"""Read completed CNN runs without modifying their training or audit files."""

import hashlib
import json

import pytest


def read(path):
    return json.loads(path.read_bytes())


def check_checkpoints(source, record):
    # Use the run's own hashes. A new training need not reproduce archive bytes.
    pattern = "seed_*/fold_*/*/"
    inner = list(source.glob(pattern + "inner_*/result.json"))
    failures = list(source.glob(pattern + "inner_*/failure.json"))
    refits = list(source.glob(pattern + "refit/result.json"))
    assert len(inner) == record["successful_inner"], source
    assert len(failures) == record["failed_inner"], source
    assert len(refits) == record["refits"], source
    for result in inner + refits:
        files = read(result)["files"]
        for name in ("weights.pt", "scaler.json", "target_scaler.json",
                     "history.csv", "checkpoint_metrics.json", "loss_weights.json"):
            path = result.parent / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == files[name], path


def completed(source, refits, *, local):
    assert source.is_dir(), f"Geçersiz deney dizini: {source}"
    marker = source / "training_complete.json"
    if not marker.exists():
        # Published summaries include verification and scores without raw runs.
        progress = source / "progress.json"
        stage = read(progress)["stage"] if progress.exists() else None
        final = (source / "outer_predictions.csv").exists() or stage == "complete"
        if local:
            final |= any(
                (source / name).exists()
                for name in (
                    "verification.json",
                    "seed_scores.csv",
                    "condition_seed_scores.csv",
                    "repository_audit/verification.json",
                )
            )
        if final:
            pytest.fail(f"Sonuçlar var ancak tamamlanma kaydı eksik: {marker}")
        return False

    record = read(marker)
    attempts = 6 * refits  # Two learning rates and three inner folds.
    assert record["inner_attempts"] == attempts and record["refits"] == refits
    assert record["successful_inner"] + record["failed_inner"] == attempts
    assert 0 <= record["failed_inner"] <= attempts
    verification = read(source / "verification.json")
    assert verification["passed"] is True and verification["refits"] == refits
    assert verification["failed_inner"] == record["failed_inner"]
    assert verification["checkpoints_reloaded"] == record["successful_inner"] + refits
    if local:
        assert verification["sensor_and_target_scalers_recomputed"] is True
        assert verification["all_outer_predictions_recomputed"] is True
        assert verification["official_test_used"] is False
        check_checkpoints(source, record)
    return True


@pytest.fixture
def completed_fd001_run():
    return completed


@pytest.fixture
def completed_cnn_archive():
    return check_archive


def check_archive(root, subset):
    documented = root / "runs" / f"{subset}_cnn4"
    alternate = root / "runs" / subset / "cnn_attention_4model"
    source = documented if documented.exists() else alternate
    local = source.exists()
    if not local:
        source = root / "results" / subset / "cnn_attention_4model"
    if not completed(source, 100, local=local):
        pytest.skip(f"{subset.upper()} için tamamlanmış ayrıntılı CNN eğitimi yok.")
    return source
