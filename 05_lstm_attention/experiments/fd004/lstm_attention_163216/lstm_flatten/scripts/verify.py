"""Recompute scalers, choices, learning diagnostics, all outer predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
from condition_preprocessing import ConditionPreprocessor
sys.path.append(str(Path(__file__).resolve().parents[6]/"02_eda_ve_on_isleme/src"))
from scaler_validation import check_sensor_scalers

def verify(out,device):
    out=Path(out);raw,x,meta,folds=setup(out,device)
    assert (out/'training_complete.json').exists(),'Full training incomplete'
    frame = raw_frame(raw)
    rows,selected=selection(out,folds)
    assert selected==json.loads((out/'selected_models.json').read_text())
    assert rows==json.loads((out/'candidate_selection.json').read_text())
    units=meta.unit_number.to_numpy();y=meta.target.to_numpy();count=0;failed=0;refits=0
    for seed in SEEDS:
        for f in folds['folds']:
            for inner in [*f['inner_folds'],None]:
                trids=f['training_engines'] if inner is None else inner['training_engines']
                vaids=f['validation_engines'] if inner is None else inner['validation_engines']
                assert not set(trids)&set(vaids)
                xx,sc=scale(raw,x,trids);tr=np.isin(units,trids);va=np.isin(units,vaids)
                ts=target_stats(y[tr],units[tr]);ts.update(fitted_engines=sorted(trids),fitted_windows=int(tr.sum()))
                candidates=CANDIDATES if inner is not None else [{k:r[k] for k in ['id','architecture','lr']} for r in selected if r['seed']==seed and r['fold']==f['fold']]
                for c in candidates:
                    p=base(out,seed,f['fold'],c)/('refit' if inner is None else f'inner_{inner["fold"]}')
                    if (p/'failure.json').exists():
                        fail=json.loads((p/'failure.json').read_text());assert fail['reason'] in NUMERICAL
                        for name,h in fail['files'].items():assert digest(p/name)==h
                        failed+=1;continue
                    r=json.loads((p/'result.json').read_text())
                    for name,h in r['files'].items():assert digest(p/name)==h
                    saved = json.loads((p/'scaler.json').read_text())
                    check_sensor_scalers(saved, sc, frame, ConditionPreprocessor.from_state)
                    assert json.loads((p/'target_scaler.json').read_text())==ts
                    assert r['identity']['training_engines']==sorted(trids)
                    assert r['identity']['validation_engines']==([] if inner is None else sorted(vaids))
                    h=pd.read_csv(p/'history.csv');assert len(h)==r['epochs_run']
                    assert h.epoch.tolist()==list(range(1,len(h)+1))
                    assert r['steps']==len(h)*int(np.ceil(tr.sum()/CONFIG['batch_size']))
                    if inner is not None:
                        early=EarlyStop()
                        for row in h.itertuples():
                            assert not early.stop
                            early.observe(row.validation_rmse,row.epoch)
                        assert early.best_epoch==r['best_epoch'];assert early.stop or len(h)==CONFIG['max_epochs']
                        assert abs(early.best-r['inner_rmse'])<1e-8
                    else:
                        recipe=next(v for v in selected if v['seed']==seed and v['fold']==f['fold'] and v['id']==c['id'])
                        assert len(h)==recipe['refit_epochs'];refits+=1
                    model=Model(c['architecture']).to(device)
                    model.load_state_dict(torch.load(p/'weights.pt',weights_only=True,map_location=device))
                    pred=predict(model,xx[va],device)*ts['scale']+ts['mean']
                    actual=scores(y[va],pred,units[va]);count+=1
                    train_pred=predict(model,xx[tr],device)*ts['scale']+ts['mean']
                    train_actual=scores(y[tr],train_pred,units[tr])
                    saved=json.loads((p/'checkpoint_metrics.json').read_text())
                    for k,v in train_actual.items():assert abs(v-saved['training'][k])<1e-5
                    if inner is not None:
                        for k,v in actual.items():assert abs(v-saved['validation'][k])<1e-5
                        assert abs(actual['engine_rmse']-r['inner_rmse'])<1e-5
                    else:
                        df=pd.read_csv(p/'outer_predictions.csv')
                        assert np.array_equal(df.unit_number,units[va]) and np.array_equal(df.end_cycle,meta.end_cycle.to_numpy()[va])
                        assert np.array_equal(df.target,y[va]);np.testing.assert_allclose(df.prediction,pred,rtol=0,atol=2e-5)
                        stored=json.loads((p/'outer_metrics.json').read_text())
                        for k,v in actual.items():assert abs(v-stored[k])<1e-5
                    print(f'VERIFY checkpoint {count}: {c["id"]}',flush=True)
    assert refits==len(SEEDS)*len(folds['folds'])*len(ARCHS)
    assert count-refits+failed==len(SEEDS)*sum(len(f['inner_folds']) for f in folds['folds'])*len(CANDIDATES)
    save(out/'verification.json',dict(passed=True,checkpoints_reloaded=count,failed_inner=failed,refits=refits,
        sensor_and_target_scalers_recomputed=True,all_outer_predictions_recomputed=True,
        selection_and_earlystop_verified=True,official_test_used=False))
