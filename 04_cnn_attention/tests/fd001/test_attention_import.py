import numpy as np
import pandas as pd
import pytest
import ast,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('adapter',ROOT/'scripts/fd001/attention_experiment.py');adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)

def test_fd001_sources():
    for name in adapter.NAMES:
        adapter.source_check(name)


def check_local_predictions(source, config):
    predictions = pd.read_csv(source / "outer_predictions.csv")
    scores = pd.read_csv(source / "seed_scores.csv")
    keys = ["architecture", "seed"]
    expected = {(c["architecture"], seed) for c in config["candidates"]
                for seed in config["seeds"]}
    assert not predictions.duplicated(keys + ["unit_number", "end_cycle"]).any()
    assert not scores.duplicated(keys).any()
    assert set(scores.set_index(keys).index) == expected
    assert np.isfinite(predictions[["prediction", "target"]]).all().all()
    groups = predictions.groupby(keys)
    assert set(groups.groups) == expected
    for row in scores.itertuples():
        group = groups.get_group((row.architecture, row.seed))
        assert len(group) == 3386 and group.unit_number.nunique() == 100
        error = group.prediction - group.target
        mse = error.pow(2).groupby(group.unit_number).mean()
        mae = error.abs().groupby(group.unit_number).mean()
        np.testing.assert_allclose(
            [np.sqrt(mse.mean()), mae.mean()],
            [row.engine_rmse, row.engine_mae], rtol=0, atol=1e-4,
        )


def test_imports_complete_and_unchanged(completed_fd001_run):
    checked = False
    for name in adapter.NAMES:
        source = ROOT / "runs" / "fd001" / name
        if not source.exists():
            continue
        config = json.loads((ROOT / "experiments" / "fd001" / name /
                             "config/experiment.json").read_bytes())
        architectures = {c["architecture"] for c in config["candidates"]}
        refits = len(architectures) * len(config["seeds"]) * config["outer_folds"]
        if completed_fd001_run(source, refits, local=True):
            check_local_predictions(source, config)
            checked = True

    # Only the original full archive is subject to the published import hashes.
    archives = [ROOT / "results/fd001" / name for name in adapter.NAMES]
    if any((p / "training_complete.json").exists() or any(p.glob("seed_[0-9]*"))
           for p in archives):
        assert adapter.check_import("cnn_attention_comparison")["checkpoints"] == 525
        assert adapter.check_import("cnn_self_attention_last")["checkpoints"] == 175
        checked = True
    if not checked:
        pytest.skip("FD001 için tamamlanmış yerel eğitim veya tam arşiv yok.")


def test_fd001_and_training_settings():
    a=json.loads((ROOT/'results/fd001/cnn_attention_comparison/protocol.json').read_text())
    b=json.loads((ROOT/'results/fd001/cnn_self_attention_last/protocol.json').read_text())
    assert a['source_sha256']==b['source_sha256']=='963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8'
    assert a['folds_sha256']==b['folds_sha256'] and a['evaluation_windows']==b['evaluation_windows']==3386
    for k in a['config']:
        if k not in ['name','candidates','pooling']:assert a['config'][k]==b['config'][k]
    assert len(a['config']['sensors'])==14

def test_last_training_functions_preserved():
    def functions(name):
        p=ROOT/'experiments/fd001'/name/'src/experiment.py'
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a=functions('cnn_attention_comparison');b=functions('cnn_self_attention_last')
    for name in ['fit','target_stats','EarlyStop','selection','run']:assert a[name]==b[name]
