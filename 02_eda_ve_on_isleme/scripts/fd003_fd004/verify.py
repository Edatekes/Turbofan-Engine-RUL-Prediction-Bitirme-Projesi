"""Verify saved train-only provenance, window metadata and dataset isolation."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from fd003_fd004.pipeline import *

for subset in ['FD003','FD004']:
    root=ROOT/f'results/{subset.lower()}';train=load_subset(subset)
    p=root/'preprocessing';protocol=json.loads((p/'protocol.json').read_text())
    assert protocol['subset']==subset and protocol['source_sha256']==FILE_SHA256[f'train_{subset}.txt']
    for name,digest in protocol['code_sha256'].items():assert file_digest(ROOT/name)==digest,(name,'source changed')
    folds=json.loads((p/'folds.json').read_text());count=0
    for method in methods(subset):
        for outer in folds['folds']:
            for stage,split in [(f"inner_{x['fold']}",x) for x in outer['inner_folds']]+[('outer_refit',outer)]:
                d=p/method/f"outer_{outer['fold']}"/stage;s=json.loads((d/'preprocessor.json').read_text());a=json.loads((d/'audit.json').read_text())
                assert s['fitted_engines']==sorted(split['training_engines'])
                assert not set(s['fitted_engines'])&set(split['validation_engines'])
                if stage.startswith('inner'):assert not set(s['fitted_engines'])&set(outer['validation_engines'])
                raw=train[train[U].isin(s['fitted_engines'])]
                assert s['fitted_rows']==len(raw)
                assert s['fitted_input_sha256']==hashlib.sha256(raw[[U,T]+SETTINGS+SENSORS].to_numpy(float).tobytes()).hexdigest()
                index=pd.read_csv(d/'window_index.csv')
                for part,ids in [('training',split['training_engines']),('validation',split['validation_engines'])]:
                    q=index[index.part==part];assert set(q[U])==set(ids)
                    assert (q.end_cycle-q.start_cycle==39).all()
                    assert ((q.end_cycle-40)%5==0).all()
                    expected=np.minimum(125,q[U].map(train.groupby(U)[T].max())-q.end_cycle)
                    np.testing.assert_array_equal(q.target,expected)
                    expected_count=sum(max(0,(len(train[train[U]==u])-40)//5+1) for u in ids)
                    assert len(q)==expected_count
                assert a['roundtrip_exact'];count+=1
    integrity=json.loads((root/'eda/integrity_verification.json').read_text());assert integrity['passed']
    assert count==20*len(methods(subset))
    save_json(p/'artifact_verification.json',dict(passed=True,subset=subset,preprocessors_checked=count,
        source_hashes_match=True,fit_engine_hashes_match=True,window_indices_targets_counts_match=True,
        official_test_fit=False,smoothing=False))
    print(subset,count,'saved fits verified')
