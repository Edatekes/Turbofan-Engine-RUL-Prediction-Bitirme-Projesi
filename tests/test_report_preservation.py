"""No training. Exercise reporting with published files and temporary outputs."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from notebook_io import publish_notebook


def test_preserve_and_rebuild(tmp_path):
    path = tmp_path / "viewer.ipynb"
    cell = nbformat.v4.new_code_cell(
        "print(42)",
        execution_count=1,
        outputs=[nbformat.v4.new_output("stream", name="stdout", text="42\n")],
    )
    publish_notebook(path, nbformat.v4.new_notebook(cells=[cell]))
    original = path.read_bytes()
    replacement = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_markdown_cell("updated")]
    )
    publish_notebook(path, replacement)
    assert path.read_bytes() == original
    publish_notebook(path, replacement, rebuild=True)
    assert nbformat.read(path, 4).cells[0].source == "updated"
    (backup,) = (tmp_path / ".notebook-backups").glob("*.ipynb")
    assert backup.read_bytes() == original


def test_published_notebooks():
    for path in ROOT.glob("*/0*_resmi_test/RESULTS.ipynb"):
        doc = json.loads(path.read_bytes())
        assert len({c["id"] for c in doc["cells"]}) == len(doc["cells"])
        nbformat.validate(doc)
    for path in (ROOT / "09_surekli_ogrenme").glob("0[12]*/reports/RESULTS.ipynb"):
        assert len(json.loads(path.read_bytes())["cells"]) == 6


def test_fd001_comparison_sources(tmp_path):
    repo = ROOT / "10_cnn_lstm_hibrit"
    root = tmp_path / repo.name
    root.mkdir()
    shutil.copy(ROOT / "notebook_io.py", tmp_path)
    shutil.copy(repo / "report_comparison.py", root)
    published = root / "fd001"
    runs = root / "runs/fd001"
    expected = pd.read_csv(repo / "fd001/comparison.csv")
    for name in expected.model:
        src = repo / "fd001" / name / "results"
        dst = published / name / "results"
        for filename in (
            "verification.json",
            "summary.json",
            "selected_models.json",
            "inner_diagnostics.csv",
            "official_test/verification.json",
            "official_test/test_seed_scores.csv",
            "official_test/test_model_scores.csv",
        ):
            (dst / filename).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src / filename, dst / filename)

    def run(*args, success=True):
        r = subprocess.run(
            [sys.executable, str(root / "report_comparison.py"), *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert (r.returncode == 0) == success, r.stderr
        return r.stderr

    run()
    output = runs / "comparison_published"
    pd.testing.assert_frame_equal(pd.read_csv(output / "comparison.csv"), expected)
    notebook = output / "COMPARISON.ipynb"
    content = notebook.read_bytes()
    (runs / expected.model.iloc[0]).mkdir()
    assert "local" in run(success=False)
    assert not (runs / "comparison_local").exists()
    run("--source", "published")
    assert notebook.read_bytes() == content
    for name in expected.model:
        shutil.copytree(published / name / "results", runs / name, dirs_exist_ok=True)
    shutil.move(published, tmp_path / "hidden")
    run()
    pd.testing.assert_frame_equal(
        pd.read_csv(runs / "comparison_local/comparison.csv"), expected
    )
