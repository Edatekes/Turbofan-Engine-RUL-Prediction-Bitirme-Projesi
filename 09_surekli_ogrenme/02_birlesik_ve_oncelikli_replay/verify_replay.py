"""Audit actual epoch replay traces, frozen references, and cross-method storage equality."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));import engine as e

from local_reports import local_reports

def main():
 assert json.loads((R/'verification.json').read_text())['passed'];summaries=[];memory=[];counts_rows=[];verified=0;storage=0
 for method in e.CFG['methods']:
  for fold in range(1,6):
   print(method, 'fold', fold, 'verified epochs so far', verified, flush=True)
   for seed in e.CFG['seeds']:
    for inner in [1,2,3,0]:
     root=R/'results'/method/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}'
     sc=json.loads((root/'scaler.json').read_text());ts=json.loads((root/'target_scaler.json').read_text())
     for stage in [1,2,3,4]:
      st=e.load(root/f'task_{stage}/state.pt');buf=st['buffer']
      # Storage must be identical to first-phase CL03, independent of learned priorities.
      previous=e.load(R.parent/'01_temel_yontemler'/'results/CL03_uniform_replay'/f'fold_{fold}'/f'seed_{seed}'/f'inner_{inner}'/f'task_{stage}/state.pt')['buffer']
      for k in ['x','y','u','task','end']:np.testing.assert_array_equal(buf[k],previous[k])
      storage+=1
      memory.append(dict(method=method,fold=fold,seed=seed,inner=inner,stage=stage,model_tensor_bytes=sum(v.numel()*v.element_size() for v in st['model'].values()),ewc_tensor_bytes=sum(v.numel()*v.element_size() for g in (st['ewc'] or {}).values() for v in g.values()),buffer_array_bytes=sum(v.nbytes for v in buf.values())))
      if stage==4:continue
      task=stage+1;p=root/f'task_{task}';h=pd.read_csv(p/'history.csv');trace=e.load(p/'replay_trace.pt');assert len(trace)==len(h);gen=np.random.default_rng(seed+task*20000);total=np.zeros(len(buf['y']),np.int64)
      m=e.Model(e.ARCH);m.load_state_dict(st['model']);bx=((buf['x']-np.array(sc['mean']))/np.array(sc['scale'])).astype('float32');start_errors=np.abs(e.predict(m,bx,ts)-buf['y']).astype('float64')
      last=None
      for row,tr in zip(h.itertuples(),trace):
       assert row.epoch==tr['epoch']
       if method in e.PRIORITY_METHODS:
        np.testing.assert_allclose(tr['start_errors'],start_errors if last is None else last,rtol=0,atol=1e-6);last=tr['end_errors'];assert np.isfinite(last).all() and (last>=0).all()
       expected=e.replay_distribution(buf,tr['start_errors'],method);np.testing.assert_allclose(tr['probabilities'],expected,rtol=0,atol=1e-14)
       counts=np.zeros(len(buf['y']),np.int64)
       for offset in range(0,int(row.current_exposure),192):
        nr=max(1,int(round(min(192,int(row.current_exposure)-offset)/3)));ix=e.sample_replay(gen,buf,expected,nr,method);np.add.at(counts,ix,1)
       np.testing.assert_array_equal(counts,tr['counts']);assert counts.sum()==row.replay_exposure;total+=counts;verified+=1
       info=dict(method=method,fold=fold,seed=seed,inner=inner,learning_task=task,epoch=row.epoch,sampled=int(counts.sum()),unique_samples=int((counts>0).sum()),never_selected_fraction=float((counts==0).mean()),probability_ess=float(1/(expected**2).sum()),probability_min=float(expected.min()),probability_max=float(expected.max()))
       if method in e.PRIORITY_METHODS:
        errors=tr['start_errors'];signal=errors if method=='CL06_residual_priority_replay' else np.maximum(0,errors-buf['reference_error'])
        info.update(error_mean=float(errors.mean()),priority_signal_mean=float(signal.mean()),priority_signal_max=float(signal.max()),zero_signal_fraction=float((signal==0).mean()))
       summaries.append(info)
      for i,n in enumerate(total):counts_rows.append(dict(method=method,fold=fold,seed=seed,inner=inner,learning_task=task,buffer_task=int(buf['task'][i]),unit=int(buf['u'][i]),end=int(buf['end'][i]),draws=int(n)))
 out=local_reports(R, create=True);pd.DataFrame(summaries).to_csv(out/'replay_epoch_diagnostics.csv',index=False);[g.to_csv(out/f'replay_actual_window_frequencies_{name}.csv',index=False) for name,g in pd.DataFrame(counts_rows).groupby('method')];pd.DataFrame(memory).to_csv(out/'state_memory.csv',index=False)
 e.save(out/'replay_verification.json',dict(passed=True,epochs_verified=verified,storage_states_matched_to_original_cl03=storage,actual_draw_counts_verified=True,priority_formulas_verified=True,task_start_recomputed_from_selected_checkpoint=True,all_epoch_updates_verified=True,source='actual saved epoch probabilities, errors and counts; RNG independently replayed'))
if __name__=='__main__':main()
