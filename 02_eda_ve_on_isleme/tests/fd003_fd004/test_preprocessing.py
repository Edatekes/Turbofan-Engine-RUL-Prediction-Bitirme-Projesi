import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from fd003_fd004.pipeline import *

@pytest.mark.parametrize('subset,method',[('FD003','standard_zscore'),('FD004','condition_zscore'),('FD004','healthy_baseline')])
def test_train_only_restore_and_chronology(subset,method):
    df=load_subset(subset);fold=make_folds(df,subset)['folds'][0];split=fold['inner_folds'][0]
    a=df[df[U].isin(split['training_engines'])];b=df[df[U].isin(split['validation_engines'])]
    p=processor(method).fit(a);state=p.state()
    assert not set(p.engines)&set(b[U])
    changed=b.copy();changed[SENSORS]=changed[SENSORS]+1000
    p.transform(changed)
    assert p.state()==state
    np.testing.assert_array_equal(p.transform(b)[SENSORS],restore(state).transform(b)[SENSORS])
    t=p.transform(b);x,meta,short=windows(t)
    for i in [0,len(meta)//2,len(meta)-1]:
        row=meta.iloc[i];g=t[(t[U]==row[U])&(t[T]>=row.start_cycle)&(t[T]<=row.end_cycle)]
        np.testing.assert_array_equal(x[i],g[SENSORS].to_numpy(np.float32))
        assert row.target==min(125,df[df[U]==row[U]][T].max()-row.end_cycle)
    with pytest.raises(ValueError):windows(t.iloc[::-1])
    with pytest.raises(ValueError):windows(t.drop(t.index[1]))
    with pytest.raises(ValueError):prepare_split(df,[1,2],[2,3],method)


def test_all_saved_folds_are_disjoint():
    for subset in ['FD003','FD004']:
        df=load_subset(subset);f=make_folds(df,subset);outer_seen=[]
        for outer in f['folds']:
            a=set(outer['training_engines']);b=set(outer['validation_engines']);assert not a&b
            outer_seen+=list(b);seen=[]
            for inner in outer['inner_folds']:
                it=set(inner['training_engines']);iv=set(inner['validation_engines'])
                assert it|iv==a and not it&iv and not (it|iv)&b;seen+=list(iv)
            assert sorted(seen)==sorted(a)
        assert sorted(outer_seen)==sorted(df[U].unique())
