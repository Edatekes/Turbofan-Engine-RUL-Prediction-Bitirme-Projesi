"""Read-only verification of all saved CL chains, recomputing evaluation metrics."""
import sys,json
from functools import lru_cache
from pathlib import Path
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'))
import engine as e
sys.path.append(str(R.parents[1]/"02_eda_ve_on_isleme/src"))
from scaler_validation import check_condition_scalers

@lru_cache(maxsize=2)
def task_inputs(task):
 return e.raw(task)

@lru_cache(maxsize=60)
def expected_scaler(task,fold,inner):
 return e.fit_inputs(task,e.raw(task),e.ids(task,fold,inner)[0])

def main():
 assert json.loads((R/'training_complete.json').read_text())['passed']
 manifest=json.loads((R/'run_manifest.json').read_text())
 for name,h in manifest.items():assert e.sha(R/name)==h
 chains=states=0
 for method in e.CFG['methods']:
  for fold in range(1,6):
   for seed in e.CFG['seeds']:
    for inner in [1,2,3,0]:
     out=R/'results'/method/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}';done=json.loads((out/'complete.json').read_text())
     for name,h in e.portable_hashes(done['files']).items():assert e.sha(out/name)==h
     m,sc,ts,tr,va,rec,initial=e.task1(fold,seed,inner);data={1:va}
     assert json.loads((out/'scaler.json').read_text())==sc
     assert json.loads((out/'target_scaler.json').read_text())==ts
     scalers={1:sc};training={1:tr}
     for t in [2,3,4]:
      saved=json.loads((out/f'task_{t}/scaler.json').read_text())
      a,b=e.ids(t,fold,inner)
      assert saved['training_engines']==sorted(a) and not set(a)&set(b)
      expected=expected_scaler(t,fold,inner)
      if t in (2,4):
       check_condition_scalers(saved, expected, lambda state: e.labels(task_inputs(t), state))
      else:
       assert saved==expected
      scalers[t]=saved
      training[t],data[t]=e.dataset(t,fold,inner,saved,ts)
     lookup={(t,u,end):idx for t,d in training.items() for idx,(u,end) in enumerate(zip(d['u'],d['end']))} if method=='CL03_uniform_replay' else {}
     tab=pd.read_csv(out/'evaluation.csv');pred=pd.read_csv(out/'predictions.csv');prev=None
     for stage in [0,1,2,3,4]:
      st=None if stage==0 else e.load(out/f'task_{stage}/state.pt');m.load_state_dict(initial if stage==0 else st['model']);states+=1
      for row in tab[tab.stage==stage].itertuples():
       d=data[row.task];p=e.predict(m,d['x'],ts);v=e.scores(d['y'],p,d['u']);assert abs(v['rmse']-row.rmse)<1e-5 and abs(v['mae']-row.mae)<1e-5
       q=pred[(pred.stage==stage)&(pred.task==row.task)];np.testing.assert_allclose(q.prediction,p,rtol=0,atol=1e-4);assert np.array_equal(q.unit,d['u']) and np.array_equal(q.end,d['end'])
      if stage:
       a,b=e.ids(stage,fold,inner)
       if method=='CL02_online_ewc':
        for k,v in st['ewc']['fisher'].items():
         assert torch.isfinite(v).all() and (v>=0).all();torch.testing.assert_close(st['ewc']['anchor'][k],st['model'][k],rtol=0,atol=0)
         if prev:assert (v>=prev['ewc']['fisher'][k]).all()
       if method=='CL03_uniform_replay':
        buf=st['buffer'];assert len(buf['y'])<=2000 and len(set(zip(buf['task'],buf['u'])))<=80
        assert buf['x'].shape==(len(buf['y']),40,14) and np.isfinite(buf['x']).all()
        normalized=e.replay_inputs(buf,scalers)
        for j,(t,u,end) in enumerate(zip(buf['task'],buf['u'],buf['end'])):
         idx=lookup[t,u,end]
         assert np.array_equal(normalized[j],training[t]['x'][idx])
         assert buf['y'][j]==training[t]['y'][idx]
        keys=set(zip(buf['task'],buf['u'],buf['end']));assert len(keys)==len(buf['y'])
        for t,u in set(zip(buf['task'],buf['u'])):assert t<=stage and u in e.ids(int(t),fold,inner)[0]
        if prev:
         historical={k for k in keys if k[0]<stage};assert historical<=set(zip(prev['buffer']['task'],prev['buffer']['u'],prev['buffer']['end']))
       if stage>1:
        f=json.loads((out/f'task_{stage}/fit.json').read_text());h=pd.read_csv(out/f'task_{stage}/history.csv');assert f['training_engines']==sorted(a)
        assert len(h)==f['epochs'] and int(h.steps.iloc[-1])==f['steps']
        if inner:
         vals=h.validation_rmse.to_numpy();assert f['best_epoch']==int(np.argmin(vals))+1
         anchor=float('inf');waiting=0
         for i,val in enumerate(vals):
          assert waiting<6
          if anchor-val>=.05:anchor=val;waiting=0
          else:waiting+=1
         assert len(h)==100 or waiting==6
        else:
         ep=[json.loads((out.parent/f'inner_{i}'/f'task_{stage}/fit.json').read_text())['best_epoch'] for i in [1,2,3]]
         assert f['epochs']==int(np.median(ep))
       prev=st
     chains+=1
     print('verified',method,fold,seed,inner,flush=True)
 e.save(R/'verification.json',dict(passed=True,chains=chains,states_loaded=states,evaluation_predictions_recomputed=True,task1_identity_verified=True,scaler_verified=True,buffer_membership_verified=True,online_fisher_accumulation_verified=True,epoch_selection_verified=True,official_test_used=False))
if __name__=='__main__':main()
