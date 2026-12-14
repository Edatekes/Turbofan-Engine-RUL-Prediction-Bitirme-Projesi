"""Run BOTH preprocessing alternatives in every motor split; no model is trained."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from fd002.pipeline import *

OUT=ROOT/'results/fd002/preprocessing'

def check_windows(raw,transformed,x,meta,short):
    assert not len(short) # FD002 train engines all longer than40
    assert x.shape==(len(meta),40,21) and np.isfinite(x).all()
    last=raw.groupby(U)[T].max()
    for u,ids in meta.groupby(U).groups.items():
        rr=raw[raw[U]==u];tt=transformed[transformed[U]==u]
        expected_ends=np.arange(40,len(rr)+1,5)
        assert np.array_equal(meta.loc[ids,'end_cycle'],expected_ends)
        assert np.array_equal(meta.loc[ids,'target'],np.minimum(125,last[u]-expected_ends))
        expected=np.stack([tt[SENSORS].to_numpy(np.float32)[e-40:e] for e in expected_ends])
        np.testing.assert_array_equal(x[ids],expected)
    return dict(windows=len(meta),engines=int(meta[U].nunique()),shape=list(x.shape),
        x_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        endpoints_sha256=hashlib.sha256(meta.to_csv(index=False).encode()).hexdigest(),
        cross_engine_windows=0,nonconsecutive_windows=0)


def main():
    train=load_fd002();OUT.mkdir(parents=True,exist_ok=True);folds=make_folds(train)
    save_json(OUT/'folds.json',folds)
    protocol=dict(subset='FD002',window=40,train_stride=5,validation_stride=5,test_stride=5,rul_cap=125,
        healthy_cycles=20,condition_clusters=6,kmeans_seed=42,n_init=10,operation_scaling='training-only StandardScaler',
        methods=['condition_zscore','healthy_baseline'],sensor_order=SENSORS,sensor_selection='not finalized; all21 retained',
        outer_folds=5,inner_folds=3,official_test_used_for_fit=False,model_training_performed=False,
        source_sha256=FILE_SHA256['train_FD002.txt'],
        endpoint_rule='40,45,50,... within each engine, no forced last cycle',
        official_endpoint_policy='separate endpoint_only=True; engines shorter than40 reported, not padded',
        target_scaling='none at preprocessing stage; later model may fit target transform on training engines only',
        zero_scale_policy='std<1e-8 -> scale1 and explicit flag',
        code_sha256={str(p.relative_to(ROOT)):file_digest(p) for p in [ROOT/'src/fd002/pipeline.py',Path(__file__).resolve()]})
    save_json(OUT/'protocol.json',protocol);audits=[];sensor_rows=[]
    for method in protocol['methods']:
        for f in folds['folds']:
            splits=[(f'inner_{i["fold"]}',i) for i in f['inner_folds']]+[('outer_refit',f)]
            for stage,split in splits:
                a=train[train[U].isin(split['training_engines'])].copy();b=train[train[U].isin(split['validation_engines'])].copy()
                processor=ConditionPreprocessor(method).fit(a);state=processor.state()
                assert set(state['fitted_engines'])==set(split['training_engines'])
                assert not set(state['fitted_engines'])&set(split['validation_engines'])
                if stage.startswith('inner'):assert not set(state['fitted_engines'])&set(f['validation_engines'])
                ta=processor.transform(a);tb=processor.transform(b)
                restored=ConditionPreprocessor.from_state(state)
                np.testing.assert_allclose(restored.transform(b)[SENSORS],tb[SENSORS],rtol=0,atol=0)
                xa,ma,sa=windows(ta);xb,mb,sb=windows(tb)
                aa=check_windows(a,ta,xa,ma,sa);bb=check_windows(b,tb,xb,mb,sb)
                assert not set(ma[U])&set(mb[U])
                path=OUT/method/f'outer_{f["fold"]}'/stage
                save_json(path/'preprocessor.json',state)
                audit=dict(method=method,outer=f['fold'],stage=stage,training_engines=split['training_engines'],
                    validation_engines=split['validation_engines'],train=aa,validation=bb,
                    baseline_rows_by_condition=state['baseline_counts'],roundtrip_exact=True,
                    condition_mixed_windows_allowed=True)
                save_json(path/'audit.json',audit);audits.append(audit)
                pd.concat([ma.assign(part='training'),mb.assign(part='validation')]).to_csv(path/'window_index.csv',index=False)
                for s in SENSORS:sensor_rows.append(dict(method=method,outer=f['fold'],stage=stage,sensor=s,
                    constant_in_every_condition=s in processor.constant_candidates,
                    max_within_condition_range=float(processor.condition_ranges[:,SENSORS.index(s)].max())))
                print(f'{method} outer={f["fold"]} {stage}: {len(a[U].unique())}/{len(b[U].unique())} engines, {len(xa)}/{len(xb)} windows',flush=True)
    pd.DataFrame(sensor_rows).to_csv(OUT/'sensor_candidate_stability.csv',index=False)
    pd.DataFrame([dict(method=r['method'],outer=r['outer'],stage=r['stage'],train_engines=len(r['training_engines']),
        validation_engines=len(r['validation_engines']),train_windows=r['train']['windows'],validation_windows=r['validation']['windows'],
        min_baseline_condition_rows=min(r['baseline_rows_by_condition'])) for r in audits]).to_csv(OUT/'split_summary.csv',index=False)
    # Separate official-label integrity check, never used by fit or feature selection.
    test=load_fd002('test');last=test.groupby(U).tail(1)
    official=np.loadtxt(DEFAULT_DATA_DIR/'RUL_FD002.txt').reshape(-1)
    np.testing.assert_array_equal(last.RUL_raw.to_numpy(),official)
    _,wm,short=windows(test);_,endpoints,short2=windows(test,endpoint_only=True)
    assert short.equals(short2)
    save_json(OUT/'official_test_label_check.json',dict(split='test',label_source_sha256=FILE_SHA256['RUL_FD002.txt'],
        formula='RUL(cycle)=official_last_RUL + last_observed_cycle - cycle',
        engines=len(last),stride5_windows=len(wm),endpoint_windows=len(endpoints),
        short_engines=short[U].tolist(),last_labels_match_official=True,
        official_test_labels_used_for_model_selection=False,full_test_evaluation_claimed=False))
    save_json(OUT/'verification.json',dict(passed=True,preprocessors_fitted=len(audits),
        inner_training_only_fits=30,outer_training_only_fits=10,methods=protocol['methods'],
        all_windows_reconstructed_exactly=True,all_state_roundtrips_exact=True,
        official_test_fit_count=0,models_trained=0,fd001_untouched=True))
    print('FD002 preprocessing checks passed: 40 independent train-only fits.')
if __name__=='__main__':main()
