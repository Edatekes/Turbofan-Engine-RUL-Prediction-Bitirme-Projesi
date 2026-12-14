import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import torch
import pytest
import train_fd002 as g
from model import GRURegressor
from train_fd001 import fit as reference_fit

@pytest.fixture
def data():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(12);x=rng.normal(size=(24,40,14)).astype(np.float32)
    units=np.repeat([1,2,3],8);y=rng.uniform(0,125,24).astype(np.float32);tr=units<3
    return x,y,units,tr,~tr

def test_reference_equivalence(tmp_path,data):
    x,y,u,tr,va=data;recipe=g.CANDIDATES[4]
    a=tmp_path/'old';b=tmp_path/'new'
    reference_fit(recipe,101,x,y,u,tr,va,a,epochs=3)
    g.fit(recipe,101,x,y,u,tr,va,b,epochs=3)
    aa=torch.load(a/'weights.pt',weights_only=True);bb=torch.load(b/'weights.pt',weights_only=True)
    for key in aa:torch.testing.assert_close(aa[key],bb[key],rtol=0,atol=0)
    pd.testing.assert_frame_equal(pd.read_csv(a/'history.csv'),pd.read_csv(b/'history.csv'),check_exact=True)

def test_exact_resume(tmp_path,data):
    x,y,u,tr,va=data;x=np.concatenate([x,x[:,:,:3]],axis=-1);recipe=g.CANDIDATES[0]
    a=tmp_path/'full';b=tmp_path/'resumed'
    g.fit(recipe,101,x,y,u,tr,va,a,epochs=3)
    g.fit(recipe,101,x,y,u,tr,va,b,epochs=3,interrupt_after=1)
    g.fit(recipe,101,x,y,u,tr,va,b,epochs=3)
    aa=torch.load(a/'weights.pt',weights_only=True);bb=torch.load(b/'weights.pt',weights_only=True)
    for key in aa:torch.testing.assert_close(aa[key],bb[key],rtol=0,atol=0)
    pd.testing.assert_frame_equal(pd.read_csv(a/'history.csv'),pd.read_csv(b/'history.csv'),check_exact=True)
    stamp=(b/'weights.pt').stat().st_mtime_ns;g.fit(recipe,101,x,y,u,tr,va,b,epochs=3)
    assert (b/'weights.pt').stat().st_mtime_ns==stamp

def test_feature_and_candidate_protocol():
    assert len(g.FEATURES)==17
    assert not set(['sensor_1','sensor_5','sensor_18','sensor_19'])&set(g.FEATURES)
    assert len(g.CANDIDATES)==8 and len(g.SEEDS)==5
    for recipe in g.CANDIDATES:
        m=GRURegressor(17,recipe)
        assert m.recurrent.num_layers==1 and not m.recurrent.bidirectional
        assert m(torch.zeros(2,40,17)).shape==(2,)

def test_selection_median():
    results=[[dict(inner_rmse=10.+c,best_epoch=e) for e in [12,31,20]] for c in range(8)]
    records,win,epoch=g.select_candidate(results)
    assert win['candidate']==1 and epoch==20
