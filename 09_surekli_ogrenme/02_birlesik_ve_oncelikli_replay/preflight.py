from pathlib import Path
import sys,json,time
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import engine as e
import numpy as np
R=e.ROOT;start=time.monotonic();checked=[]
for f in range(1,6):
 for s in e.CFG['seeds']:
  for inner in [1,2,3,0]:
   m,sc,ts,tr,va,rec,initial=e.task1(f,s,inner)
   score=e.evaluate(m,va,ts)
   if inner:assert abs(score['rmse']-rec['inner_rmse'])<1e-5
   else:
    best=[json.loads((e.task1_dir(f,s,i)/'result.json').read_text())['best_epoch'] for i in [1,2,3]]
    assert rec['best_epoch']==int(np.median(best))
   checked.append(dict(fold=f,seed=s,inner=inner,rmse=score['rmse']))
print('100 Task1 checkpoints verified',flush=True)
smoke=R/'smoke_runs';smoke.mkdir(exist_ok=True)
for method in e.CFG['methods']:
 m,sc,ts,tr1,va1,rec,initial=e.task1(1,101,1);tr2,va2=e.dataset(2,1,1,sc,ts);ewc=buf=None
 if method in e.EWC_METHODS:
  fisher,stats=e.fisher(m,tr1,1101);ewc=dict(fisher=fisher,anchor=e.state(m));e.save(smoke/'fisher_stats.json',stats)
 if method in e.REPLAY_METHODS:buf=e.update_buffer(None,tr1,sc,1101,m,ts,method)
 e.fit(m,tr2,[va1,va2],ts,sc,method,101,2,smoke/method,ewc,buf,budget=2)
 print('Smoke passed:',method,flush=True)
e.save(R/'preflight.json',dict(passed=True,task1_checked=checked,smoke_methods=e.CFG['methods'],seconds=time.monotonic()-start,official_test_used=False,smoke_excluded_from_results=True))
