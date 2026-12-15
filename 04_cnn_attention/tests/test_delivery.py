"""Check published CNN files even when per-epoch training archives are absent."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset,name,refits", [
    ("fd001", "cnn_attention_comparison", 75),
    ("fd001", "cnn_self_attention_last", 25),
    ("fd002", "cnn_attention_4model", 100),
    ("fd004", "cnn_attention_4model", 100),
])
def test_delivery(dataset, name, refits):
    package = ROOT / "experiments" / dataset / name
    output = ROOT / "results" / dataset / name
    hashes = json.loads((package / "provenance/imported_results_sha256.json").read_bytes())
    required = {"protocol.json", "seed_scores.csv", "summary.json", "verification.json",
                "model_architecture.json", "optimizer_config.json", "overfitting_summary.csv"}
    if dataset != "fd001":
        required.update({"condition_seed_scores.csv", "condition_error_summary.csv",
                         "condition_alignment.json", "transition_seed_scores.csv"})
    for relative in required:
        assert (output / relative).is_file(), relative
        assert relative in hashes
    for relative, digest in hashes.items():
        path = output / relative
        if path.is_file():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative
    audit = json.loads((output / "verification.json").read_bytes())
    assert audit["passed"] and audit["refits"] == refits
    assert audit["sensor_and_target_scalers_recomputed"]
    assert audit["official_test_used"] is False
    assert audit["checkpoints_reloaded"] == refits * 7
    protocol = json.loads((output / "protocol.json").read_bytes())
    manifest = (package / "package_manifest.json").read_bytes()
    accepted = {json.loads(manifest)["pre_report_package_sha256"], hashlib.sha256(manifest).hexdigest()}
    if dataset == "fd001":
        accepted.add(json.loads(manifest)["previous_package_sha256"])
    assert protocol["package_sha256"] in accepted
