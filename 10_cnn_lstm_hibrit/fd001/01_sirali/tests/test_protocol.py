import sys,json
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import experiment as e
import test_inference as ti
from common import *
from model import Model

def test_grid_and_architecture():
    configure('cpu');assert len(e.CANDIDATES)==8
    assert len(set(c['id'] for c in e.CANDIDATES))==8
    assert e.CONFIG['max_epochs']==100 and e.CONFIG['patience']==10 and e.CONFIG['min_delta']==.03
    assert e.SEEDS==[101,211,307,1001,2030]
    for c in e.CANDIDATES:
        m=Model(c);assert m.lstm.dropout==0 and m.lstm.num_layers==1 and m.lstm.hidden_size==c['hidden']
        assert m.dropout.p==.3;m.eval();x=torch.randn(2,40,14)
        assert m.cnn(x.transpose(1,2)).shape==(2,32,40)
        assert m(x).shape==(2,)
        m(x).sum().backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        opt=e.optimizer(m,c);assert isinstance(opt,torch.optim.Adagrad)
        assert opt.defaults['initial_accumulator_value']==.1 and opt.defaults['lr_decay']==0
        assert opt.defaults['weight_decay']==c['weight_decay']
        with torch.no_grad():m.cnn.conv2.weight.zero_();m.cnn.conv2.bias.fill_(-1)
        assert (m.cnn(x.transpose(1,2))==-1).all(),'Unexpected ReLU after second conv'
    z=torch.randn(2,48,40)
    torch.testing.assert_close(torch.nn.Flatten(1)(torch.nn.AdaptiveAvgPool1d(1)(z)),z.mean(-1))

def test_weights_scaler():
    u=np.array([1,1,1,2]);y=np.array([0.,1.,2.,10.]);w=weights(u)
    assert np.isclose(w[:3].sum(),w[3]);s=e.target_stats(y,u);assert np.isclose(s['mean'],5.5)
    z=(y-s['mean'])/s['scale'];np.testing.assert_allclose(z*s['scale']+s['mean'],y)

def test_split_scalers_and_test_labels():
    raw,x,meta,folds=load_data();assert x.shape[1:]==(40,14)
    f=folds['folds'][0];ids=f['training_engines'];assert not set(ids)&set(f['validation_engines'])
    xx,state=scale(raw,x,ids)
    altered=raw.copy();altered[~np.isin(raw[:,0],ids),5:]+=100
    _,state2=scale(altered,x,ids);assert state==state2
    xt,tm=ti.inputs(state);assert xt.shape[1:]==(40,14) and tm.unit_number.nunique()==NTEST
    labels=np.loadtxt(ROOT/f'data/RUL_{DATASET}.txt')
    last=tm[tm.is_final].sort_values('unit_number');np.testing.assert_array_equal(last.raw_RUL,labels)
    for u,g in tm.groupby('unit_number'):
        assert np.allclose(g.raw_RUL,labels[u-1]+g.end_cycle.max()-g.end_cycle)
    assert np.isfinite(xt).all()

def test_earlystop():
    early=e.EarlyStop();early.observe(10,1)
    for i in range(2,12):early.observe(10-i*.001,i)
    assert early.stop and early.best_epoch==11

def test_lock(tmp_path):
    with e.RunLock(tmp_path):
        with pytest.raises(RuntimeError):
            with e.RunLock(tmp_path):pass

def test_resume(tmp_path):
    dev=configure('cpu');raw,x,meta,folds=load_data();f=folds['folds'][0]['inner_folds'][0]
    xx,sc=scale(raw,x,f['training_engines']);ids=f['training_engines'][:3];vs=f['validation_engines'][:2]
    mask=meta.unit_number.isin(ids+vs)&(meta.end_cycle<=45);mm=meta[mask].reset_index(drop=True);xx=xx[mask]
    c=e.CANDIDATES[-1]
    for p in [tmp_path/'a',tmp_path/'b']:e.save(p/'scaler.json',sc)
    e.fit(c,101,xx,mm,ids,vs,tmp_path/'a',dev,budget=3)
    e.fit(c,101,xx,mm,ids,vs,tmp_path/'b',dev,budget=3,interrupt_after=1)
    e.fit(c,101,xx,mm,ids,vs,tmp_path/'b',dev,budget=3)
    assert state_hash(torch.load(tmp_path/'a/weights.pt',weights_only=True))==state_hash(torch.load(tmp_path/'b/weights.pt',weights_only=True))

def test_end_to_end_no_training_in_test(tmp_path,monkeypatch):
    import verify,report
    dev=configure('cpu');raw,x,meta,folds=load_data();mask=meta.end_cycle<=45
    monkeypatch.setattr(e,'load_data',lambda:(raw[raw[:,1]<=45],x[mask],meta[mask].reset_index(drop=True),folds))
    monkeypatch.setitem(e.CONFIG,'max_epochs',2)
    candidates=[e.CANDIDATES[0],e.CANDIDATES[-1]]
    for m in [e,verify,report]:
        monkeypatch.setattr(m,'SEEDS',[101]);monkeypatch.setattr(m,'CANDIDATES',candidates)
    e.setup(tmp_path,dev);e.save(tmp_path/'preflight.json',dict(passed=True,package_sha256=e.validate_package(),environment=environment(dev)))
    with e.RunLock(tmp_path) as lock:
        e.run(tmp_path,dev,lock);verify.verify(tmp_path,dev);report.report(tmp_path)
        def forbidden(*args,**kwargs):raise AssertionError('Test phase must not train')
        monkeypatch.setattr(e,'fit',forbidden)
        monkeypatch.setattr(torch.optim.Adagrad,'step',forbidden)
        ti.test_inference(tmp_path,dev,lock)
        assert json.loads((tmp_path/'official_test/verification.json').read_text())['new_training_runs']==0
        assert len(pd.read_csv(tmp_path/'official_test/test_model_scores.csv'))==10
