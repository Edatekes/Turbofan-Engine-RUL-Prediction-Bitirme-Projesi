import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from fd002.pipeline import *
import pytest

@pytest.fixture(scope='module')
def train():return load_fd002()

@pytest.fixture(scope='module')
def folds(train):return make_folds(train)

def test_fd002_groups(train,folds):
    assert train[U].nunique()==260 and len(train)==53759
    seen=[]
    for f in folds['folds']:
        assert len(f['training_engines'])==208 and len(f['validation_engines'])==52
        seen+=f['validation_engines'];iv=[]
        for i in f['inner_folds']:
            assert not set(i['training_engines'])&set(i['validation_engines'])
            assert set(i['training_engines']+i['validation_engines'])==set(f['training_engines'])
            assert not set(i['training_engines'])&set(f['validation_engines'])
            iv+=i['validation_engines']
        assert sorted(iv)==sorted(f['training_engines'])
    assert sorted(seen)==list(range(1,261))

@pytest.mark.parametrize('method',['condition_zscore','healthy_baseline'])
def test_fit_scope_and_roundtrip(train,folds,method):
    i=folds['folds'][0]['inner_folds'][0];a=train[train[U].isin(i['training_engines'])];b=train[train[U].isin(i['validation_engines'])]
    p=ConditionPreprocessor(method).fit(a);before=p.state();changed=b.copy();changed[SENSORS]=changed[SENSORS]+10000
    changed[SETTINGS]=changed[SETTINGS]+2
    p.transform(changed);assert before==p.state() # transform never learns
    p2=ConditionPreprocessor.from_state(before)
    np.testing.assert_array_equal(p.transform(b)[SENSORS],p2.transform(b)[SENSORS])
    cc=p.conditions(a);mask=np.ones(len(a),bool) if method=='condition_zscore' else a[T].to_numpy()<=20
    for c in range(6):
        g=a.loc[(cc==c)&mask,SENSORS]
        np.testing.assert_allclose(p.means[c],g.mean(),rtol=1e-12)
        np.testing.assert_allclose(p.variances[c],g.var(ddof=0),atol=1e-15,rtol=1e-10)
    # RUL labels cannot affect conditions or normalization.
    aa=a.copy();aa[['RUL_raw','RUL_125']]=-999
    pp=ConditionPreprocessor(method).fit(aa)
    # Parallel K-Means reductions can round the last digits differently.
    expected, actual = before.copy(), pp.state()
    for key in ("centers_raw", "centers_standardized"):
        np.testing.assert_allclose(actual.pop(key), expected.pop(key),
                                   rtol=0, atol=1e-12, equal_nan=False, strict=True)
    assert actual == expected
    np.testing.assert_array_equal(pp.conditions(train), p.conditions(train))

def test_chronological_mixed_conditions(train):
    a=train[train[U].isin([1,2])].copy();a['condition']=np.arange(len(a))%6
    x,m,short=windows(a)
    assert not len(short)
    np.testing.assert_array_equal(x[0],a[a[U]==1][SENSORS].iloc[:40].to_numpy(np.float32))
    assert m.iloc[1].start_cycle==6 and m.iloc[1].end_cycle==45
    assert m.iloc[0].target==min(125,len(a[a[U]==1])-40)
    with pytest.raises(ValueError):windows(a[a.condition==0])
    with pytest.raises(ValueError):windows(a,sensors=[U])

def test_short_and_endpoint():
    rows=[]
    for u,n in [(1,39),(2,43)]:
        for t in range(1,n+1):rows.append({U:u,T:t,**{s:float(t) for s in SENSORS},'RUL_raw':n-t+10,'RUL_125':n-t+10})
    df=pd.DataFrame(rows);x,m,short=windows(df);assert len(x)==1 and short[U].tolist()==[1]
    assert m.end_cycle.tolist()==[40]
    x,m,short=windows(df,endpoint_only=True);assert m.end_cycle.tolist()==[43] and m.target.tolist()==[10]

def test_official_rul_formula():
    t=load_fd002('test');offset=np.loadtxt(DEFAULT_DATA_DIR/'RUL_FD002.txt')
    np.testing.assert_array_equal(t.groupby(U).tail(1).RUL_raw,offset)
    assert (t.groupby(U).RUL_raw.diff().dropna()==-1).all()
    assert (t.RUL_125<=125).all()

def test_overlap_rejected(train):
    with pytest.raises(ValueError):prepare_split(train,[1,2],[2,3],'condition_zscore')
