import sys,json
from pathlib import Path
import numpy as np,torch,pytest
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
import engine as e

def test_folds_and_weights():
 for t in range(1,5):
  val=[]
  for fold in range(1,6):
   a,b=e.ids(t,fold,0);val+=b
   for inner in [1,2,3]:
    x,y=e.ids(t,fold,inner);assert set(x)|set(y)==set(a)
  assert len(val)==len(set(val))
 u=np.array([1,1,1,2]);err=np.array([1.,2.,3.,4.]);assert np.isclose(np.mean(e.weights(u)*err**2),((1+4+9)/3+16)/2)

def test_fisher_per_sample_matches_loop():
 e.seedall(17);m=e.Model(e.ARCH);d=dict(x=np.random.randn(4,40,14).astype('float32'),z=np.array([-.5,0,1,2],dtype='float32'),u=np.array([1,1,1,2]))
 f,stats=e.fisher(m,d,101,limit=2048);expected={k:torch.zeros_like(v) for k,v in m.named_parameters()}
 w=e.weights(d['u'])/4
 m.eval()
 for i in range(4):
  m.zero_grad();(.5*(m(torch.from_numpy(d['x'][i:i+1])).squeeze()-float(d['z'][i])).square()).backward()
  for k,p in m.named_parameters():expected[k]+=p.grad.square()*float(w[i])
 for k in f:torch.testing.assert_close(f[k],expected[k],rtol=2e-4,atol=1e-6)
 assert stats['samples']==4

def test_task1_reuse_and_buffer():
 m,sc,ts,tr,va,rec,initial=e.task1(1,101,1)
 metric=e.evaluate(m,va,ts);assert abs(metric['rmse']-rec['inner_rmse'])<1e-5
 buf=e.update_buffer(None,tr,sc,102)
 assert len(set(buf['u']))==len(set(tr['u'])) and len(buf['u'])<=2000
 assert not set(buf['u'])&set(va['u'])
 tr2,_=e.dataset(2,1,1,sc,ts);new=e.update_buffer(buf,tr2,sc,103)
 oldids=set(zip(buf['task'],buf['u'],buf['end']));retained=set(zip(new['task'][new['task']==1],new['u'][new['task']==1],new['end'][new['task']==1]))
 assert retained<=oldids and len(set(zip(new['task'],new['u'])))<=80

@pytest.mark.parametrize('method',e.CFG['methods'])
def test_resume_equivalence(tmp_path,method):
 m,sc,ts,tr,va,_,_=e.task1(1,101,1)
 # Small synthetic subset for an optimizer/RNG recovery check, never a reported experiment.
 tr={k:(v[:16] if isinstance(v,np.ndarray) else v) for k,v in tr.items()}
 initial=e.state(m);a=tmp_path/'a';b=tmp_path/'b'
 ewc=buf=None
 if method in e.EWC_METHODS:
  f,_=e.fisher(m,tr,101);ewc=dict(fisher=f,anchor=initial)
 if method in e.REPLAY_METHODS:buf=e.update_buffer(None,tr,sc,102,m,ts,method)
 e.fit(m,tr,[],ts,sc,method,101,2,a,ewc,buf,budget=2);expected=e.state(m)
 m.load_state_dict(initial);e.fit(m,tr,[],ts,sc,method,101,2,b,ewc,buf,budget=2,interrupt=1)
 e.fit(m,tr,[],ts,sc,method,101,2,b,ewc,buf,budget=2)
 for k,v in m.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
