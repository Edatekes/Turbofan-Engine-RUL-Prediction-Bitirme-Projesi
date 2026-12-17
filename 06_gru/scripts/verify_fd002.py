"""Independent full-data reconstruction, all checkpoint metrics, CV selection."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import train_fd002 as g
from model import GRURegressor
from fd002.pipeline import *
from scaler_validation import check_sensor_scalers
import torch

def main():
    from official_test import check_output
    check_output(g.OUT)
    import tempfile
    temp=tempfile.TemporaryDirectory()
    g.CACHE=Path(temp.name)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    protocol=json.loads((g.OUT/'protocol.json').read_text())
    for path,h in protocol['source_hashes'].items():assert g.digest(g.ROOT/"src"/path)==h
    raw=load_fd002();folds=make_folds(raw)['folds'];count=0;prep=0;all_predictions=[]
    for f in folds:
      for stage,split in [(f'inner_{i["fold"]}',i) for i in f['inner_folds']]+[('refit',f)]:
        a=raw[raw[U].isin(split['training_engines'])];b=raw[raw[U].isin(split['validation_engines'])]
        p=g.OUT/'preprocessing'/f'fold_{f["fold"]}'/stage
        cp=ConditionPreprocessor().fit(a);saved=json.loads((p/'preprocessor.json').read_text())
        check_sensor_scalers(saved, cp.state(), raw, ConditionPreprocessor.from_state)
        if stage.startswith('inner'):assert not set(cp.engines)&set(f['validation_engines'])
        xa,ma,sa=windows(cp.transform(a),g.FEATURES);xb,mb,sb=windows(cp.transform(b),g.FEATURES)
        assert not len(sa) and not len(sb)
        cache=g.CACHE/f"fold_{f['fold']}"/f"{stage}.npz"
        cache.parent.mkdir(parents=True,exist_ok=True)
        np.savez(cache,x=np.concatenate([xa,xb]),y=np.concatenate([ma.target,mb.target]).astype(np.float32),
                 units=np.concatenate([ma[U],mb[U]]),tr=np.arange(len(ma)+len(mb))<len(ma))
        assert g.digest(cache)==json.loads((p/'cache.json').read_text())['sha256']
        x,y,u,tr=g.load_cache(f['fold'],stage)
        np.testing.assert_array_equal(x,np.concatenate([xa,xb]));assert tr.sum()==len(ma)
        np.testing.assert_array_equal(y,np.concatenate([ma.target,mb.target]).astype(np.float32))
        np.testing.assert_array_equal(u,np.concatenate([ma[U],mb[U]]));prep+=1
    for seed in g.SEEDS:
      for f in folds:
        base=g.OUT/f'seed_{seed}'/f'fold_{f["fold"]}';all_results=[[] for _ in g.CANDIDATES]
        for inner in range(1,4):
          x,y,u,tr=g.load_cache(f['fold'],f'inner_{inner}');va=~tr
          for ci,recipe in enumerate(g.CANDIDATES,1):
            p=base/f'inner_{inner}'/f'candidate_{ci}';r=json.loads((p/'result.json').read_text());h=pd.read_csv(p/'history.csv')
            for name,sha in r['files'].items():assert g.digest(p/name)==sha
            assert r['recipe']==recipe and r['seed']==seed
            assert r['training_engines']==sorted(np.unique(u[tr]).tolist())
            assert r['validation_engines']==sorted(np.unique(u[va]).tolist())
            assert r['training_windows']==int(tr.sum())
            assert r['best_epoch']==int(h.loc[h.validation_rmse.idxmin(),'epoch'])
            assert np.isclose(r['inner_rmse'],h.validation_rmse.min())
            assert r['optimizer_steps']==len(h)*int(np.ceil(tr.sum()/128))
            assert r['checkpoint_steps']==r['best_epoch']*int(np.ceil(tr.sum()/128))
            anchor=float('inf');waiting=0
            for idx,row in h.iterrows():
                if anchor-row.validation_rmse>=.05:anchor=row.validation_rmse;waiting=0
                else:waiting+=1
                assert waiting<12 or idx==len(h)-1
            assert waiting>=12 or len(h)==100
            model=GRURegressor(17,recipe);model.load_state_dict(torch.load(p/'weights.pt',weights_only=True))
            val=g.scores(y[va],g.predict(model,x[va]),u[va])['engine_rmse'];train=g.scores(y[tr],g.predict(model,x[tr]),u[tr])['engine_rmse']
            assert abs(val-r['inner_rmse'])<1e-5
            assert abs(train-h.iloc[r['best_epoch']-1].training_rmse)<1e-5
            all_results[ci-1].append(r);count+=1
        rec,win,ep=g.select_candidate(all_results);sel=json.loads((base/'selection.json').read_text())
        assert sel==dict(candidates=rec,winner=win,refit_epochs=ep)
        x,y,u,tr=g.load_cache(f['fold'],'refit');te=~tr;p=base/'refit';r=json.loads((p/'result.json').read_text())
        for name,sha in r['files'].items():assert g.digest(p/name)==sha
        assert r['epochs_run']==ep and r['best_epoch']==ep
        recipe=g.CANDIDATES[win['candidate']-1];assert r['recipe']==recipe
        assert r['training_engines']==sorted(f['training_engines']) and not r['validation_engines']
        assert r['optimizer_steps']==ep*int(np.ceil(tr.sum()/128))
        model=GRURegressor(17,recipe);model.load_state_dict(torch.load(p/'weights.pt',weights_only=True))
        pred=g.predict(model,x[te]);df=pd.read_csv(base/'predictions.csv');meta=pd.read_csv(g.OUT/'preprocessing'/f'fold_{f["fold"]}'/'refit/window_index.csv')
        np.testing.assert_array_equal(df[U],u[te]);np.testing.assert_array_equal(df.end_cycle,meta.loc[te,'end_cycle'])
        np.testing.assert_array_equal(df.target,y[te]);np.testing.assert_allclose(df.prediction,pred,atol=2e-5,rtol=0)
        saved=json.loads((base/'selected.json').read_text())
        actual=g.scores(y[te],pred,u[te])
        for k,v in actual.items():assert abs(saved['evaluation'][k]-v)<1e-5
        count+=1;all_predictions.append(df);print(f'VERIFIED seed={seed} fold={f["fold"]} checkpoints={count}',flush=True)
    assert count==625 and prep==20
    df=pd.concat(all_predictions,ignore_index=True);assert len(df)==44090
    for seed,gg in df.groupby('seed'):
        assert gg[U].nunique()==260 and not gg.duplicated([U,'end_cycle']).any()
        actual=g.scores(gg.target.to_numpy(),gg.prediction.to_numpy(),gg[U].to_numpy())
        stored=pd.read_csv(g.OUT/'seed_scores.csv').set_index('seed').loc[seed]
        for k,v in actual.items():assert abs(stored[k]-v)<1e-5
    pd.testing.assert_frame_equal(df,pd.read_csv(g.OUT/"oof_predictions.csv"))
    g.save(g.OUT/'verification.json',dict(passed=True,checkpoints_reloaded=count,preprocessors_refitted=prep,
        all_windows_reconstructed=True,all_inner_and_outer_predictions_verified=True,official_test_used=False))
if __name__=='__main__':main()
