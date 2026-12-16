"""Independently reload all inner/refit checkpoints and validate nested selection."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from train_fd001 import OUT,CFG,SEEDS,CANDIDATES,prepare,train_mask,select_candidate
from common import save,digest,predict,scores
from model import GRURegressor
from data_loader import load_data,DEFAULT_DATA_DIR
from fd001_preprocessing import FEATURES

def verify_scaler(raw,engines,folder,x):
    values=raw.loc[raw.unit_number.isin(engines),FEATURES].to_numpy()
    scaler=StandardScaler().fit(values);audit=json.loads((folder/'scaler.json').read_text())
    assert audit['fitted_engines']==engines and audit['fitted_rows']==len(values)
    np.testing.assert_allclose(scaler.mean_,audit['mean']);np.testing.assert_allclose(scaler.scale_,audit['scale'])
    return scaler.transform(x.reshape(-1,14)).reshape(x.shape).astype(np.float32)

def check_files(folder):
    r=json.loads((folder/'result.json').read_text())
    for n,h in r['files'].items():assert digest(folder/n)==h
    return r,pd.read_csv(folder/'history.csv')

def main():
    from official_test import check_output
    check_output(OUT)
    for name in ('protocol.json', 'selected_models.json', 'summary.json'):
        if not (OUT / name).is_file():
            raise FileNotFoundError(OUT / name)
    torch.set_num_threads(1);x,meta,folds=prepare();units=meta.unit_number.to_numpy();y=meta.target.to_numpy()
    raw=load_data(DEFAULT_DATA_DIR,subset='FD001',split='train',auto_download=False)
    count=0;refits=0;all_predictions=[]
    for seed in SEEDS:
        for split in folds:
            base=OUT/f'seed_{seed}'/f"fold_{split['fold']}";candidates=[[] for _ in CANDIDATES]
            for inner in split['inner_folds']:
                folder=base/f"inner_{inner['fold']}";trids=inner['training_engines'];vaids=inner['validation_engines']
                xx=verify_scaler(raw,trids,folder,x);va=np.isin(units,vaids);tr=train_mask(meta,trids)
                for ci,recipe in enumerate(CANDIDATES):
                    where=folder/f'candidate_{ci+1}';r,h=check_files(where)
                    assert r['training_windows']==int(tr.sum()) and r['training_engines']==sorted(trids)
                    assert r['best_epoch']==int(h.loc[h.validation_rmse.idxmin(),'epoch'])
                    assert np.isclose(r['inner_rmse'],h.validation_rmse.min())
                    assert r['optimizer_steps']==len(h)*int(np.ceil(tr.sum()/128))
                    assert r['checkpoint_steps']==r['best_epoch']*int(np.ceil(tr.sum()/128))
                    assert r['recipe']==recipe and r['seed']==seed
                    anchor=float('inf');waiting=0
                    for idx,row in h.iterrows():
                        if anchor-row.validation_rmse>=.05:anchor=row.validation_rmse;waiting=0
                        else:waiting+=1
                        assert waiting<12 or idx==len(h)-1
                    assert waiting>=12 or len(h)==100
                    model=GRURegressor(14,recipe);model.load_state_dict(torch.load(where/'weights.pt',weights_only=True))
                    assert np.isclose(scores(y[va],predict(model,xx[va]),units[va])['engine_rmse'],r['inner_rmse'],rtol=1e-6)
                    assert np.isclose(scores(y[tr],predict(model,xx[tr]),units[tr])['engine_rmse'],h.loc[h.validation_rmse.idxmin(),'training_rmse'],rtol=1e-6)
                    candidates[ci].append(r);count+=1
            records,winner,epochs=select_candidate(candidates);selection=json.loads((base/'selection.json').read_text())
            assert records==selection['candidates'] and winner==selection['winner'] and epochs==selection['refit_epochs']
            folder=base/'refit';xx=verify_scaler(raw,split['training_engines'],folder,x);r,h=check_files(folder)
            tr=train_mask(meta,split['training_engines']);te=np.isin(units,split['validation_engines'])
            assert r['epochs_run']==epochs==len(h) and r['training_engines']==sorted(split['training_engines'])
            assert r['optimizer_steps']==epochs*int(np.ceil(tr.sum()/128)) and 'validation_rmse' not in h
            model=GRURegressor(14,CANDIDATES[winner['candidate']-1]);model.load_state_dict(torch.load(folder/'weights.pt',weights_only=True))
            p=predict(model,xx[te]);saved=pd.read_csv(base/'predictions.csv');assert (p>=0).all()
            np.testing.assert_array_equal(saved[['unit_number','end_cycle','raw_RUL','target']],meta.loc[te,['unit_number','end_cycle','raw_RUL','target']])
            np.testing.assert_allclose(p,saved.prediction,rtol=1e-6,atol=1e-5)
            selected=json.loads((base/'selected.json').read_text())
            assert selected['candidate']==winner['candidate'] and selected['refit_epochs']==epochs
            assert selected['recipe']==CANDIDATES[winner['candidate']-1]
            for name,mask in [('training_stride5',tr),('training_stride1',np.isin(units,split['training_engines'])),('evaluation',te)]:
                actual=scores(y[mask],predict(model,xx[mask]),units[mask])
                for key,value in actual.items():assert np.isclose(value,selected[name][key],rtol=1e-6)
            all_predictions.append(saved);refits+=1
        print(f'verified seed {seed}: {count} inner models / {refits} refits',flush=True)
    oof=pd.read_csv(OUT/'oof_predictions.csv');joined=pd.concat(all_predictions,ignore_index=True)
    pd.testing.assert_frame_equal(oof,joined)
    recorded=pd.read_csv(OUT/'seed_scores.csv').set_index('seed')
    for seed,g in oof.groupby('seed'):
        assert len(g)==16731 and g.unit_number.nunique()==100 and not g.duplicated(['unit_number','end_cycle']).any()
        independent=float(np.sqrt(((g.prediction-g.target)**2).groupby(g.unit_number).mean().mean()))
        assert np.isclose(independent,recorded.loc[seed,'engine_rmse'])
    assert count==600 and refits==25
    print('625 checkpoints verified.')
if __name__=='__main__':main()
