import importlib.util,sys
from pathlib import Path
import numpy as np,pandas as pd,torch,pytest
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'));import engine as e

def tiny_buffer():return dict(x=np.zeros((4,40,14),dtype='float32'),y=np.zeros(4,dtype='float32'),task=np.array([1,1,1,1]),u=np.array([1,1,1,2]),end=np.array([40,45,50,40]),reference_error=np.array([1.,1.,3.,1.]))

def test_priority_math_and_motor_balance():
 b=tiny_buffer();err=np.array([1.,2.,4.,9.])
 for method,base in [('CL06_residual_priority_replay',err),('CL07_forgetting_priority_replay',np.array([0.,1.,1.,8.]))]:
  p=e.replay_distribution(b,err,method);q=(base[:3]+.001)**.6
  np.testing.assert_allclose(p[:3],q/q.sum()*.5,rtol=0,atol=1e-14);assert p[3]==.5
  draw=e.sample_replay(np.random.default_rng(55),b,p,50000,method)
  assert abs(np.mean(draw==3)-.5)<.01
  np.testing.assert_allclose(np.bincount(draw,minlength=4)/len(draw),p,atol=.01)
 p=e.replay_distribution(b,np.zeros(4),'CL07_forgetting_priority_replay');np.testing.assert_allclose(p,[1/6,1/6,1/6,.5])
 np.testing.assert_allclose(e.replay_distribution(b,None,'CL04_ewc_uniform_replay'),np.full(4,.25))

def test_storage_and_reference_errors():
 m,sc,ts,tr,va,rec,initial=e.task1(1,101,1)
 b=e.update_buffer(None,tr,sc,1101,m,ts,'CL07_forgetting_priority_replay');plain=e.base_update_buffer(None,tr,sc,1101)
 for k in plain:np.testing.assert_array_equal(b[k],plain[k])
 x=((b['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32');err=np.abs(e.predict(m,x,ts)-b['y']);np.testing.assert_array_equal(err,b['reference_error'])
 p=e.replay_distribution(b,err,'CL07_forgetting_priority_replay')
 for u in np.unique(b['u']):assert np.isclose(p[b['u']==u].sum(),1/len(np.unique(b['u'])))
 tr2,_=e.dataset(2,1,1,sc,ts)
 with torch.no_grad():m.output.bias.add_(2)
 new=e.update_buffer(b,tr2,sc,2101,m,ts,'CL07_forgetting_priority_replay');ref={tuple(k):v for k,v in zip(zip(b['task'],b['u'],b['end']),b['reference_error'])}
 for j,k in enumerate(zip(new['task'],new['u'],new['end'])):
  if k[0]==1:assert new['reference_error'][j]==ref[tuple(k)]
 x=((new['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32');err=np.abs(e.predict(m,x,ts)-new['y']);ix=new['task']==2;np.testing.assert_array_equal(new['reference_error'][ix],err[ix])

@pytest.mark.parametrize('method',['CL02_online_ewc','CL03_uniform_replay'])
def test_old_method_numerics_unchanged(tmp_path,method):
 spec=importlib.util.spec_from_file_location('original_cl_engine',R.parent/'01_temel_yontemler'/'src/engine.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
 m,sc,ts,tr,va,rec,initial=e.task1(1,101,1);tr={k:(v[:24] if isinstance(v,np.ndarray) else v) for k,v in tr.items()};initial=e.state(m);ewc=buf=None
 if method=='CL02_online_ewc':
  f,_=e.fisher(m,tr,101);ewc=dict(fisher=f,anchor=initial)
 else:buf=e.base_update_buffer(None,tr,sc,102)
 original.fit(m,tr,[],ts,sc,method,101,2,tmp_path/'old',ewc,buf,budget=2);expected=e.state(m)
 m.load_state_dict(initial);e.fit(m,tr,[],ts,sc,method,101,2,tmp_path/'new',ewc,buf,budget=2)
 for k,v in m.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
