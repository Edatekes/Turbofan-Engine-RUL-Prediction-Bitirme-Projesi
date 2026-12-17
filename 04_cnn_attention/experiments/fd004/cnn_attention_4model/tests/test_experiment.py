import sys, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
import pytest

@pytest.fixture(scope='module')
def data():return load_data()

def test_protocol_data_and_groups(data):
    raw,x,m,folds=data
    assert raw.shape==(61249,26) and x.shape[1:]==(40,len(SENSORS))
    assert len(SEEDS)==5 and len(CANDIDATES)==8
    assert ((m.end_cycle-40)%5==0).all()
    for u in range(1,250):
        n=int(sum(raw[:,0]==u));g=m[m.unit_number==u]
        assert g.end_cycle.tolist()==list(range(40,n+1,5))
        np.testing.assert_array_equal(g.target,np.minimum(125,n-g.end_cycle))
    for f in folds['folds']:
        for i in f['inner_folds']:
            assert not set(i['training_engines'])&set(f['validation_engines'])
            assert not set(i['validation_engines'])&set(f['validation_engines'])

def test_target_weighting_and_roundtrip():
    y=np.array([0,10,100.]);u=np.array([1,1,2]);s=target_stats(y,u)
    assert s['mean']==52.5
    np.testing.assert_allclose((y-s['mean'])/s['scale']*s['scale']+s['mean'],y)
    w=weights(u);assert np.isclose(w[:2].sum(),w[2])
    assert np.isclose(np.average(((y-s['mean'])/s['scale'])**2,weights=w),1.)

def test_scaler_training_only(data):
    raw,x,m,f=data;ids=f['folds'][0]['inner_folds'][0]['training_engines']
    from condition_preprocessing import ConditionPreprocessor

    original, sc = scale(raw, x, ids)
    changed = raw.copy()
    changed[~np.isin(raw[:, 0], ids), 5:] += 9999
    perturbed, other = scale(changed, x, ids)

    # Parallel K-Means reductions can round the last digits differently.
    expected, actual = sc.copy(), other.copy()
    for key in ("centers_raw", "centers_standardized"):
        np.testing.assert_allclose(actual.pop(key), expected.pop(key),
                                   rtol=0, atol=1e-12, equal_nan=False, strict=True)
    assert actual == expected
    frame = raw_frame(raw)
    np.testing.assert_array_equal(
        ConditionPreprocessor.from_state(sc).conditions(frame),
        ConditionPreprocessor.from_state(other).conditions(frame),
    )
    training = m.unit_number.isin(ids).to_numpy()
    np.testing.assert_array_equal(original[training], perturbed[training])

@pytest.mark.parametrize('a',ARCHS)
def test_shape_gradient_and_eval(a):
    configure('cpu');seed_all(101);model=Model(a);x=torch.randn(3,40,len(SENSORS))
    z=model.features(x);assert z.shape==(3,40,16)
    y,alpha=model(x,return_pool_weights=True);assert y.shape==(3,)
    if alpha is not None:
        assert alpha.shape==(3,40);torch.testing.assert_close(alpha.sum(1),torch.ones(3))
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval();torch.testing.assert_close(model(x),model(x),rtol=0,atol=0)

def test_causal_cnn_and_batch_isolation():
    configure('cpu');seed_all(1);m=Model(ARCHS[0]).eval();x=torch.randn(2,40,len(SENSORS));xx=x.clone();xx[:,20:]+=5
    torch.testing.assert_close(m.features(x)[:,:20],m.features(xx)[:,:20],rtol=0,atol=0)
    for a in ARCHS:
        m=Model(a).eval();y=m(x);xx=x.clone();xx[1]+=100
        torch.testing.assert_close(m(x)[0],m(xx)[0],rtol=0,atol=0)

def test_earlystop_best_distinct_from_anchor():
    e=EarlyStop()
    for epoch,v in enumerate([10,9.98,9.97,9.96,9.96,9.96,9.96],1):e.observe(v,epoch)
    assert e.stop and e.best_epoch==4 and e.best==9.96

def test_lock(tmp_path):
    with RunLock(tmp_path):
        with pytest.raises(RuntimeError):
            with RunLock(tmp_path):pass
    assert not (tmp_path/'.run_lock').exists()

@pytest.mark.parametrize('c',CANDIDATES,ids=[c['id'] for c in CANDIDATES])
def test_resume_and_completed_skip(c,tmp_path,data):
    raw,x,m,folds=data;configure('cpu')
    i=folds['folds'][0]['inner_folds'][0];ids=i['training_engines'][:2];vs=i['validation_engines'][:2]
    xx,sc=scale(raw,x,ids);mask=m.unit_number.isin(ids+vs)&(m.end_cycle<=55);mm=m[mask].reset_index(drop=True);xx=xx[mask]
    p=tmp_path/'a';q=tmp_path/'b'
    for z in [p,q]:save(z/'scaler.json',sc)
    fit(c,101,xx,mm,ids,vs,p,torch.device('cpu'),budget=3)
    fit(c,101,xx,mm,ids,vs,q,torch.device('cpu'),budget=3,interrupt_after=1)
    fit(c,101,xx,mm,ids,vs,q,torch.device('cpu'),budget=3)
    assert state_hash(torch.load(p/'weights.pt',weights_only=True))==state_hash(torch.load(q/'weights.pt',weights_only=True))
    pd.testing.assert_frame_equal(pd.read_csv(p/'history.csv'),pd.read_csv(q/'history.csv'),check_exact=True)
    mt=(q/'weights.pt').stat().st_mtime_ns
    fit(c,101,xx,mm,ids,vs,q,torch.device('cpu'),budget=3)
    assert mt==(q/'weights.pt').stat().st_mtime_ns

def test_checkpoint_backup_fallback(tmp_path):
    checkpoint(tmp_path/'resume.pt',{'epoch':1},backup=True)
    checkpoint(tmp_path/'resume.pt',{'epoch':2},backup=True)
    assert read_resume(tmp_path)['epoch']==2
    (tmp_path/'resume.pt').write_bytes(b'interrupted write')
    assert read_resume(tmp_path)['epoch']==1

def test_linear_can_predict_negative_standardized_target():
    m=Model(ARCHS[0]).eval()
    with torch.no_grad():
        m.output.weight.zero_();m.output.bias.fill_(-1.)
    torch.testing.assert_close(m(torch.zeros(2,40,len(SENSORS))),torch.full((2,),-1.))

def test_engine_balanced_metrics():
    result=scores(np.zeros(3),np.array([1,1,3.]),np.array([1,1,2]))
    assert np.isclose(result['engine_rmse'],np.sqrt(5.))
    assert result['engine_mae']==2.

def test_condition_annotation_uses_training_centroids(data):
    raw,x,m,folds=data;ids=folds['folds'][0]['training_engines']
    _,state=scale(raw,x,ids);annotated=attach_conditions(raw,m,state)
    from condition_preprocessing import ConditionPreprocessor
    p=ConditionPreprocessor.from_state(state);frame=raw_frame(raw);labels=p.conditions(frame)
    for idx in [0,len(m)//2,len(m)-1]:
        row=m.iloc[idx];where=np.flatnonzero((raw[:,0]==row.unit_number)&(raw[:,1]==row.end_cycle))[0]
        assert annotated.iloc[idx].condition==labels[where]
        assert annotated.iloc[idx].last_step_transition==(labels[where]!=labels[where-1])
    assert not set(state['fitted_engines'])&set(folds['folds'][0]['validation_engines'])

def test_condition_error_is_engine_balanced():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from condition_report import aggregate
    frame=pd.DataFrame({'unit_number':[1,1,2],'target':[0,0,0],'prediction':[1,1,3]})
    result=aggregate(frame)
    assert np.isclose(result['rmse'],np.sqrt(5)) and result['mae']==2 and result['bias']==2
