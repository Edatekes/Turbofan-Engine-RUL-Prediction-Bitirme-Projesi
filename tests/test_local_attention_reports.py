"""Local reporting must leave published and prior results untouched."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_reports as reports


def test_local_report_isolation(tmp_path, monkeypatch):
    published = tmp_path / "results/fd001"
    published.mkdir(parents=True)
    reference = published / "OFFICIAL_TEST_REPORT.md"
    reference.write_bytes(b"published")
    monkeypatch.setattr(sys, "argv", ["report_test.py", "--dataset", "fd001"])
    architectures = ["a", "b", "c", "d"]

    def run():
        reports.main(tmp_path, "CNN", architectures, lambda ds, arch: arch, project=False)

    with pytest.raises(SystemExit) as error:
        run()
    assert error.value.code != 0
    for arch in architectures:
        folder = tmp_path / "runs/test/fd001" / arch
        folder.mkdir(parents=True)
        (folder / "verification.json").write_bytes(b"{}")

    def compare(runs, ds, arch, experiment, project):
        assert runs == tmp_path / "runs"
        return None, None, {"test_files": {}}

    def publish(folder, *args):
        (folder / reference.name).write_bytes(b"local")

    monkeypatch.setattr(reports, "compare", compare)
    monkeypatch.setattr(reports, "dataset_report", publish)
    run()
    root = tmp_path / "runs/local_reports"
    first = next(root.glob("*/OFFICIAL_TEST_REPORT.md"))
    first.write_bytes(b"previous")
    run()
    assert len(list(root.iterdir())) == 2

    def interrupted(folder, *args):
        publish(folder)
        raise OSError("interrupted")

    monkeypatch.setattr(reports, "dataset_report", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        run()
    assert len(list(root.iterdir())) == 2
    assert first.read_bytes() == b"previous"
    assert reference.read_bytes() == b"published"
