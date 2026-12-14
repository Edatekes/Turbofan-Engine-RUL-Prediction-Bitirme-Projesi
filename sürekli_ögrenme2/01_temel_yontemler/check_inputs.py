"""Training-only split and transformation checks, without any optimizer steps."""
from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
import engine as e

def main():
 from task1 import selections, resolve
 choices=selections()
 for f,seed in choices:
  for i in range(4):
   resolve(choices,f,seed,i)
 for t in range(1,5):
  r=e.raw(t)
  for f in range(1,6):
   for i in range(4):
    a,b=e.ids(t,f,i)
    assert set(a+b)==(set(e.ids(t,f,0)[0]) if i else set(r[:,0]))
    if t==1:continue
    sc=e.fit_inputs(t,r,a)
    if t==2:
     ref=root.parents[1]/'09_surekli_ogrenme/04_fd002_normalizasyon/results'/f'fold_{f}/seed_101/inner_{i}/condition_scaler.json'
     if ref.is_file():
      saved=json.loads(ref.read_text())
     else:
      # Check against the training-only FD002 diagnostic without running its optimizer.
      sys.path.insert(0,str(root.parents[1]/'09_surekli_ogrenme/04_fd002_normalizasyon/src'))
      from experiment import fit_condition
      saved=fit_condition(r,a)
     assert saved['training_engines']==sorted(a)
     for k in ['centers','op_mean','op_scale']:np.testing.assert_allclose(sc[k],saved[k],rtol=0,atol=1e-10)
    z=r[np.isin(r[:,0],a)]
    c=e.labels(z,sc)
    assert len(np.unique(c))==(1 if t==3 else 6)
    for k in np.unique(c):
     n=sc if t==3 else sc['sensors'][str(k)]
     expected=e.StandardScaler().fit(z[c==k][:,e.COLS])
     for field,v in [('mean',expected.mean_),('scale',expected.scale_)]:
      np.testing.assert_allclose(n[field],v,rtol=0,atol=1e-10)
  print('OK',t,flush=True)
 e.save(root/'input_checks.json',dict(task1_sources=100,partitions=80,scalers_checked=60,official_test_used=False))
if __name__=='__main__':main()
