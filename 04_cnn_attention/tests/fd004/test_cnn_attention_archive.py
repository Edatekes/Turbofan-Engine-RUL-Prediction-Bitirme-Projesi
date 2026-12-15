import pytest
import ast,importlib.util,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2];P=R/'experiments/fd004/cnn_attention_4model';O=R/'results/fd004/cnn_attention_4model'
def test_archived_training_source_matches_manifest():
    manifest=json.loads((P/'package_manifest.json').read_text())['files']
    for n,h in manifest.items():
        if n.startswith(('src/','config/')) or n in ['scripts/verify.py','scripts/preflight.py','scripts/report.py','scripts/condition_report.py']:
            assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h

def test_fit_and_selection_match_fd001_reference():
    def nodes(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    a=nodes(P/'src/experiment.py');b=nodes(R/'experiments/fd001/cnn_attention_comparison/src/experiment.py')
    for name in ['fit','EarlyStop','target_stats','selection']:assert a[name]==b[name]

def test_protocol_and_preprocessing_are_fd004_only():
    c=json.loads((P/'config/experiment.json').read_text());f=json.loads((P/'config/folds.json').read_text())
    assert c['subset']=='FD004' and f['subset']=='FD004'
    assert c['sensors']==[x for x in range(1,22) if x not in [1,5,18,19]]
    assert c['seeds']==[101,211,307,1001,2030] and len(c['candidates'])==8
    assert c['window']==40 and c['rul_cap']==125
    assert c['train_stride']==c['validation_stride']==c['outer_stride']==5
    for fold in f['folds']:
        assert (len(fold['training_engines']),len(fold['validation_engines'])) in [(199,50),(200,49)]
        assert not set(fold['training_engines'])&set(fold['validation_engines'])

def test_all_final_predictions_and_condition_metrics():
    local = R / "runs" / P.parent.name / P.name
    source = local if local.is_dir() else O
    if source == O and not any((O / f).exists() for f in ("outer_predictions.csv", "training_complete.json")) and not any(O.glob("seed_[0-9]*")):
        pytest.skip("Ayrıntılı dış tahminler yerel CNN eğitimi tamamlandığında denetlenir.")
    v=json.loads((source/'verification.json').read_text());assert v['passed'] and v['refits']==100
    p=pd.read_csv(source/'outer_predictions.csv');scores=pd.read_csv(source/'condition_seed_scores.csv')
    assert p.groupby(['architecture','seed']).size().eq(10403).all()
    assert p.groupby(['architecture','seed']).unit_number.nunique().eq(249).all()
    assert not p.duplicated(['architecture','seed','unit_number','end_cycle']).any()
    assert len(scores) == 4 * 5 * 6
    assert not scores.duplicated(["architecture", "seed", "condition"]).any()
    assert p.groupby(["architecture","seed"]).ngroups == 20
    for row in scores.itertuples():
        g=p[(p.architecture==row.architecture)&(p.seed==row.seed)&(p.condition==int(row.condition[1:])-1)].copy()
        g['e']=g.prediction-g.target;g['se']=g.e**2;g['ae']=abs(g.e)
        means=g.groupby('unit_number')[['e','se','ae']].mean()
        assert np.isclose(np.sqrt(means.se.mean()),row.rmse)
        assert np.isclose(means.ae.mean(),row.mae) and np.isclose(means.e.mean(),row.bias)
        assert row.motors==len(means) and row.windows==len(g)
