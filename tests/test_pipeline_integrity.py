"""Validate every manual recovery entry point without starting training."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    path
    for pattern in (
        "04_cnn_attention/experiments/fd001/*",
        "05_lstm_attention/experiments/*/*/*",
        "10_cnn_lstm_hibrit/fd*/*",
    )
    for path in ROOT.glob(pattern + "/package_manifest.json")
]


def test_package_coverage():
    hybrid = ROOT / "10_cnn_lstm_hibrit"
    assert {p.parent for p in PACKAGES if hybrid in p.parents} == {
        hybrid / subset / model
        for subset in ("fd001", "fd002")
        for model in ("01_sirali", "02_paralel")
    }
    assert len(PACKAGES) == 18


@pytest.mark.parametrize(
    "manifest", PACKAGES, ids=lambda p: p.parent.relative_to(ROOT).as_posix()
)
def test_recovery_entry(manifest):
    files = json.loads(manifest.read_bytes())["files"]
    for name in ("scripts/pipeline.py", "src/experiment.py"):
        assert (
            hashlib.sha256((manifest.parent / name).read_bytes()).hexdigest()
            == files[name]
        )
    tree = ast.parse((manifest.parent / "scripts/pipeline.py").read_bytes())
    calls = [
        ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    ]
    assert "os.kill" not in calls
    assert calls.count("unlock_run") == 1
