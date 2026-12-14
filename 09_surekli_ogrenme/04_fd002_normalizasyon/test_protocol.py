import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from experiment import *
class Checks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.r=raw();cls.a,cls.b=ids(1,1);cls.src,cls.sc,cls.ts=source(1,101,1);cls.c=fit_condition(cls.r,cls.a)
 def test_train_only(self):
  altered=self.r.copy();altered[np.isin(altered[:,0],self.b),2:]+=99999
  self.assertEqual(self.c,fit_condition(altered,self.a))
  self.assertFalse(set(self.a)&set(self.b))
 def test_pair_and_chronology(self):
  tr,va=dataset(self.r,self.a,self.b,'frozen_fd001',self.sc,self.ts,self.c)
  tc,vc=dataset(self.r,self.a,self.b,'condition_zscore_fd002',self.sc,self.ts,self.c)
  for x,y in [(tr,tc),(va,vc)]:
   for k in ['u','end','y','z','condition']:np.testing.assert_array_equal(x[k],y[k])
  for d,arm in [(tr,'frozen_fd001'),(tc,'condition_zscore_fd002')]:
   for i in [0,len(d['u'])//2,len(d['u'])-1]:
    g=self.r[self.r[:,0]==d['u'][i]];end=d['end'][i]
    expected=transform(g[end-40:end],arm,self.sc,self.c)
    np.testing.assert_array_equal(d['x'][i],expected)
    self.assertEqual(d['y'][i],min(125,len(g)-end))
 def test_constant_scaling(self):
  p=self.c
  for n in p['sensors'].values():self.assertTrue(np.all(np.array(n['scale'])>0))
  z=transform(self.r,'condition_zscore_fd002',self.sc,p)
  self.assertTrue(np.isfinite(z).all())
 def test_resume_exact(self):
  tr,va=dataset(self.r,self.a,self.b,'condition_zscore_fd002',self.sc,self.ts,self.c)
  def short(d):return {k:(v[:80] if isinstance(v,np.ndarray) else v) for k,v in d.items()}
  tr,va=short(tr),short(va)
  def model():
   E.seedall(101);m=Model('cnn_self_attention_last');m.load_state_dict(torch.load(self.src/'weights.pt',weights_only=True));return m
  with tempfile.TemporaryDirectory() as tmp:
   m1=model();E.fit(m1,tr,[va],self.ts,self.sc,'CL01_finetuning',101,2,Path(tmp)/'full',None,None,budget=2)
   m2=model();E.fit(m2,tr,[va],self.ts,self.sc,'CL01_finetuning',101,2,Path(tmp)/'resume',None,None,budget=2,interrupt=1)
   m2=model();E.fit(m2,tr,[va],self.ts,self.sc,'CL01_finetuning',101,2,Path(tmp)/'resume',None,None,budget=2)
   for k,v in m1.state_dict().items():self.assertTrue(torch.equal(v,m2.state_dict()[k]))
 def test_motor_balance(self):
  u=np.array([1,1,1,2]);w=E.weights(u)
  self.assertAlmostEqual(w[u==1].sum(),w[u==2].sum())
if __name__=='__main__':unittest.main()
