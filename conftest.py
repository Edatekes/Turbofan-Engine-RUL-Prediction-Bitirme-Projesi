"""Keep independent experiment packages with identical import names isolated."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
TASK1 = ROOT / "04_cnn_attention/runs/fd001/cnn_self_attention_last"
# These are executable inference commands, not tests.
collect_ignore_glob = ["10_cnn_lstm_hibrit/*/*/scripts/test_inference.py"]


def pytest_addoption(parser):
    parser.addoption(
        "--run-fit-checks",
        action="store_true",
        help="Include short optimizer and resume runs on experiment data",
    )


def pytest_collection_modifyitems(config, items):
    for item in items:
        name = item.name.split("[")[0]
        if name in {
            "test_resume_and_completed_skip",
            "test_end_to_end_no_training_in_test",
            "test_resume",
            "test_resume_equivalence",
            "test_old_method_numerics_unchanged",
        }:
            if not config.getoption("--run-fit-checks"):
                item.add_marker(
                    pytest.mark.skip(reason="Short training requires --run-fit-checks")
                )


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    """Gate only continual-learning tests that load the local FD001 CNN."""
    if item.name.split("[")[0] not in {
        "test_task1_reuse_and_buffer",
        "test_resume_equivalence",
        "test_storage_and_reference_errors",
        "test_old_method_numerics_unchanged",
    }:
        return

    marker = TASK1 / "training_complete.json"
    verification = TASK1 / "verification.json"
    if not marker.exists():
        # Preflight and interrupted runs already have a directory and may have weights.
        if any((TASK1 / name).exists() for name in (
            "verification.json", "repository_audit/verification.json",
            "outer_predictions.csv", "seed_scores.csv",
        )):
            pytest.fail(f"FD001 tamamlanma kaydı eksik: {marker}")
        pytest.skip("FD001 CNN Self-Attention Last eğitimi henüz tamamlanmadı.")

    record = json.loads(marker.read_bytes())
    assert record["inner_attempts"] == 150 and record["refits"] == 25
    assert record["successful_inner"] + record["failed_inner"] == 150
    # The training script writes the marker before it verifies the checkpoints.
    if not verification.exists() and (TASK1 / ".run_lock").is_dir():
        pytest.skip("FD001 CNN doğrulaması henüz tamamlanmadı.")
    # task1_dir validates verification.json, the selection and checkpoint hashes.


class PackageTests(pytest.File):
    def collect(self):
        yield PackageRun.from_parent(self, name="isolated")


class PackageRun(pytest.Item):
    def runtest(self):
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "--tb=short",
            "--disable-warnings",
            str(self.path),
        ]
        if self.config.getoption("--run-fit-checks"):
            command.append("--run-fit-checks")
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            env={
                **os.environ,
                "PYTHONUTF8": "1",
                "PYTEST_ADDOPTS": "",
            },
        )
        if result.returncode:
            pytest.fail(result.stdout + result.stderr, pytrace=False)
        reporter = self.config.pluginmanager.get_plugin("terminalreporter")
        if reporter:
            reporter.write_line(
                f"\n{self.path.relative_to(ROOT)}\n{result.stdout.strip()}"
            )


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    parts = module_path.relative_to(ROOT).parts
    if "experiments" in parts or parts[0] in {
        "06_gru",
        "09_surekli_ogrenme",
        "10_cnn_lstm_hibrit",
    }:
        # A single explicit file already has its own interpreter, including
        # direct invocations with a ::test_name selector.
        args = parent.config.args
        if len(args) == 1 and Path(args[0].split("::")[0]).resolve() == module_path:
            return None
        return PackageTests.from_parent(parent, path=module_path)
