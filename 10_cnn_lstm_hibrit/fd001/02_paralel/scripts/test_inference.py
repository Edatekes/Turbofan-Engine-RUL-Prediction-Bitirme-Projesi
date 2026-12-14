"""Inference only. No fit(), optimizer, hyperparameter search, or epoch selection."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from model import Model
from experiment import setup,recipe,base,save

def inputs(state):
    raw=np.loadtxt(ROOT/f'data/test_{DATASET}.txt');labels=np.loadtxt(ROOT/f'data/RUL_{DATASET}.txt')
    assert raw.shape==(TEST_ROWS,26) and labels.shape==(NTEST,)
    assert np.isfinite(raw).all() and np.isfinite(labels).all() and (labels>=0).all()
    assert np.array_equal(np.unique(raw[:,0]),np.arange(1,NTEST+1))
    if CONDITION_WISE:
        from condition_preprocessing import ConditionPreprocessor
        frame=ConditionPreprocessor.from_state(state).transform(raw_frame(raw))
        values=frame[[f'sensor_{s}' for s in SENSORS]].to_numpy(np.float32);conditions=frame.condition.to_numpy()
    else:
        values=((raw[:,np.array(SENSORS)+4]-np.array(state['mean']))/np.array(state['scale'])).astype(np.float32)
        conditions=np.zeros(len(raw),int)
    windows=[];rows=[]
    for u in range(1,NTEST+1):
        mask=raw[:,0]==u;g=raw[mask];v=values[mask];cond=conditions[mask];length=len(g)
        assert np.array_equal(g[:,1],np.arange(1,length+1))
        endpoints=list(range(40,length+1,5)) if length>=40 else [length]
        for end in sorted(set(endpoints+[length])):
            z=v[max(0,end-40):end];pad=40-len(z)
            if pad:z=np.concatenate([np.repeat(z[:1],pad,axis=0),z])
            cw=cond[max(0,end-40):end]
            truth=float(labels[u-1]+length-end)
            windows.append(z);rows.append(dict(unit_number=u,end_cycle=end,raw_RUL=truth,target=min(125.,truth),
                is_stride5=end in endpoints,is_final=end==length,left_padding=pad,condition=int(cond[end-1]),
                last_step_transition=bool(end>1 and cond[end-1]!=cond[end-2]),
                window_transition_count=int(np.sum(cw[1:]!=cw[:-1])),conditions_in_window=int(len(np.unique(cw)))))
    return np.stack(windows),pd.DataFrame(rows)

def test_inference(out,device,lock):
    out=Path(out);setup(out,device)
    assert json.loads((out/'verification.json').read_text())['passed'],'Nested training must be complete and verified'
    selected=json.loads((out/'selected_models.json').read_text());dest=out/'official_test';dest.mkdir(exist_ok=True)
    frames=[];scorerows=[];provenance=[];conditions=[]
    for r in selected:
        c=recipe(r);p=base(out,r['seed'],r['fold'],c)/'refit'
        rec=json.loads((p/'result.json').read_text())
        for name,h in rec['files'].items():assert digest(p/name)==h
        before=digest(p/'weights.pt');sc=json.loads((p/'scaler.json').read_text());ts=json.loads((p/'target_scaler.json').read_text())
        assert sc['fitted_engines']==rec['identity']['training_engines']==ts['fitted_engines']
        x,df=inputs(sc);model=Model(c).to(device)
        model.load_state_dict(torch.load(p/'weights.pt',map_location=device,weights_only=True))
        df['prediction']=predict(model,x,device)*ts['scale']+ts['mean']
        for key in ['seed','fold']:df[key]=r[key]
        df['candidate_id']=c['id'];frames.append(df)
        for scope,mask in [('stride5',df.is_stride5),('official_last',df.is_final)]:
            g=df[mask];scorerows.append(dict(seed=r['seed'],fold=r['fold'],scope=scope,
                **scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit_number.to_numpy())))
            if CONDITION_WISE:
                for cond,q in g.groupby('condition'):
                    conditions.append(dict(seed=r['seed'],fold=r['fold'],scope=scope,condition=int(cond),motors=int(q.unit_number.nunique()),windows=len(q),
                        **scores(q.target.to_numpy(),q.prediction.to_numpy(),q.unit_number.to_numpy())))
        assert before==digest(p/'weights.pt'),'Inference changed weights'
        provenance.append(dict(seed=r['seed'],fold=r['fold'],candidate_id=c['id'],checkpoint=str(p.relative_to(out)),sha256=before,
            train_engines=sc['fitted_engines'],centers_raw=sc.get('centers_raw'),settings_scale=sc.get('settings_scale')))
        lock.ping(f'TEST ONLY seed={r["seed"]} fold={r["fold"]}')
        print(f'TEST inference only: seed={r["seed"]} fold={r["fold"]}',flush=True)
    allpred=pd.concat(frames,ignore_index=True);allpred.to_csv(dest/'test_predictions.csv',index=False)
    table=pd.DataFrame(scorerows);table.to_csv(dest/'test_model_scores.csv',index=False)
    cols=['engine_rmse','engine_mae','window_rmse','window_mae']
    # These are means across five existing models, NOT ensemble-prediction scores.
    ss=table.groupby(['scope','seed'])[cols].mean().reset_index();ss.to_csv(dest/'test_seed_scores.csv',index=False)
    summary=ss.groupby('scope')[cols].agg(['mean','std']);summary.to_csv(dest/'test_summary.csv')
    save(dest/'checkpoint_provenance.json',provenance)
    if CONDITION_WISE:
        from scipy.optimize import linear_sum_assignment
        ref=np.array(provenance[0]['centers_raw']);scale=np.array(provenance[0]['settings_scale'])
        for q in provenance:
            cost=np.linalg.norm((np.array(q['centers_raw'])[:,None,:]-ref[None,:,:])/scale,axis=2)
            a,b=linear_sum_assignment(cost);assert np.array_equal(a,b),'Cannot pool differently labelled conditions'
        cd=pd.DataFrame(conditions);cd.to_csv(dest/'condition_model_scores.csv',index=False)
        cd.groupby(['scope','seed','condition'])[cols].mean().reset_index().to_csv(dest/'condition_seed_scores.csv',index=False)
    save(dest/'verification.json',dict(passed=True,models_used=len(provenance),new_training_runs=0,
        unchanged_nested_checkpoints=True,selection_source='nested selected_models.json',test_used_for_selection=False))
    report=['# '+DATASET+' — doğrudan test çıkarımı',
      'Bu aşamada eğitim veya ayar seçimi yapılmadı. Nested CV sırasında kaydedilen her dış-fold refit modeli kendi sensör/hedef scaler kayıtlarıyla kullanıldı.',
      'test_model_scores.csv: her seed/fold modelinin ayrı skoru. test_seed_scores.csv: aynı seed içindeki beş model skorunun aritmetik ortalaması; ensemble tahmin skoru değildir.',
      'test_summary.csv: seed ortalamalarının ortalaması ve örnek standart sapması. Fold modelleri bağımsız tekrarlar gibi yorumlanmaz. Teste göre kazanan seçilmedi.',
      'stride5: 40,45,50,... gözlem sonuna kadar. Geçmişi40tan kısa motorlarda son gözlem, ilk gözlemi sola tekrarlayarak doldurulur.',
      'official_last: her motorun son gözleminden bir tahmin; stride5 ana skorundan ayrı. Ara çevrim hedefi = resmî son RUL + son gözlem çevrimi - pencere bitiş çevrimi; ardından cap125.',
      'Negatif veya125üstü tahminler kırpılmadı. SHAP/LIME bu pakete dahil değil.',summary.to_string()]
    (dest/'report.md').write_text('\n\n'.join(report)+'\n')
    print(ss.to_string(index=False),flush=True)

# CLI function, not a pytest test.
test_inference.__test__=False

# CLI function, not a pytest test.
test_inference.__test__=False
