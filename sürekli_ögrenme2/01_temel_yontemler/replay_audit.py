"""Reconstruct uniform replay draws from the dedicated RNG and recorded batch counts.
These are deterministic reconstructed diagnostics, not independently captured runtime logs.
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));import engine as e
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "09_surekli_ogrenme"))
from local_reports import local_reports
assert json.loads((R/'verification.json').read_text())['passed']
rows=[];summary=[];memory=[]
for method in e.CFG['methods']:
 for fold in range(1,6):
  for seed in e.CFG['seeds']:
   for inner in [0,1,2,3]:
    root=R/'results'/method/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}'
    for stage in range(1,5):
     state=e.load(root/f'task_{stage}/state.pt');model_bytes=sum(v.numel()*v.element_size() for v in state['model'].values());ewc_bytes=sum(v.numel()*v.element_size() for group in (state['ewc'] or {}).values() for v in group.values());buf=state['buffer'];buffer_bytes=sum(v.nbytes for v in buf.values()) if buf is not None else 0
     memory.append(dict(method=method,fold=fold,seed=seed,inner=inner,stage=stage,model_tensor_bytes=model_bytes,ewc_tensor_bytes=ewc_bytes,buffer_array_bytes=buffer_bytes,measurement='persisted arrays only; not process peak RSS'))
     if method!='CL03_uniform_replay' or stage==4:continue
     task=stage+1;h=pd.read_csv(root/f'task_{task}/history.csv');gen=np.random.default_rng(seed+task*20000);counts=np.zeros(len(buf['y']),dtype=np.int64)
     for row in h.itertuples():
      n=int(row.current_exposure);replays=0
      for offset in range(0,n,192):
       nr=max(1,int(round(min(192,n-offset)/3)));ix=gen.integers(0,len(counts),nr);np.add.at(counts,ix,1);replays+=nr
      assert replays==row.replay_exposure
     for j,count in enumerate(counts):rows.append(dict(fold=fold,seed=seed,inner=inner,learning_task=task,buffer_task=int(buf['task'][j]),unit=int(buf['u'][j]),end=int(buf['end'][j]),draws=int(count)))
     summary.append(dict(fold=fold,seed=seed,inner=inner,learning_task=task,unique_replayed=int((counts>0).sum()),total_replayed=int(counts.sum()),never_selected_fraction=float((counts==0).mean()),empirical_frequency_ess=float(counts.sum()**2/(counts.astype(float)**2).sum()),probability_ess=len(counts),source='reconstructed independent replay RNG'))
out=local_reports(R, create=True);pd.DataFrame(rows).to_csv(out/'replay_window_frequencies.csv',index=False);pd.DataFrame(summary).to_csv(out/'replay_frequency_summary.csv',index=False);pd.DataFrame(memory).to_csv(out/'state_memory.csv',index=False)
