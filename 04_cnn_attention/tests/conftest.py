"""Identify completed conditional CNN runs before checking their predictions."""

import json

import pytest


@pytest.fixture
def completed_cnn_archive():
    # Evaluate integrity inside the test so damaged files are reported as failures.
    return check_archive


def check_archive(root, subset):
    local = root / "runs" / subset / "cnn_attention_4model"
    archive = root / "results" / subset / "cnn_attention_4model"
    source = local if local.exists() else archive
    assert source.is_dir(), f"Geçersiz deney dizini: {source}"
    marker = source / "training_complete.json"
    if not marker.exists():
        # Published summaries include verification and scores even without raw runs.
        progress = source / "progress.json"
        stage = (
            json.loads(progress.read_bytes())["stage"] if progress.exists() else None
        )
        final = (source / "outer_predictions.csv").exists() or stage == "complete"
        if source == local:
            final |= any(
                (source / name).exists()
                for name in (
                    "verification.json",
                    "condition_seed_scores.csv",
                    "repository_audit/verification.json",
                )
            )
        if final:
            pytest.fail(f"Sonuçlar var ancak tamamlanma kaydı eksik: {marker}")
        pytest.skip(f"{subset.upper()} için tamamlanmış ayrıntılı CNN eğitimi yok.")

    record = json.loads(marker.read_bytes())
    assert record["inner_attempts"] == 600 and record["refits"] == 100
    assert record["successful_inner"] + record["failed_inner"] == 600
    assert 0 <= record["failed_inner"] <= 600
    verification = json.loads((source / "verification.json").read_bytes())
    assert verification["passed"] is True and verification["refits"] == 100
    assert verification["failed_inner"] == record["failed_inner"]
    assert verification["checkpoints_reloaded"] == record["successful_inner"] + 100
    return source
