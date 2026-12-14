"""Out-of-fold condition error analysis, never used for model selection."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import scores,save,np,pd
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

def aggregate(g):
    sc=scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit_number.to_numpy())
    e=g.assign(error=g.prediction-g.target).groupby('unit_number').error.mean()
    return dict(motors=int(g.unit_number.nunique()),windows=len(g),rmse=sc['engine_rmse'],mae=sc['engine_mae'],bias=float(e.mean()),
        rul_mean_motor_balanced=float(g.groupby('unit_number').target.mean().mean()),rul_min=float(g.target.min()),rul_median_window=float(g.target.median()),rul_max=float(g.target.max()))

def condition_report(out):
    out=Path(out);df=pd.read_csv(out/'outer_predictions.csv')
    # Canonical IDs already lexicographically ordered in each training fit.
    # Verify correspondence using only saved training centroids, no outcome data.
    states=[json.loads(p.read_text()) for p in sorted(out.glob('seed_*/fold_*/*/refit/scaler.json'))]
    reference=np.array(states[0]['centers_raw']);scale=np.array(states[0]['settings_scale']);checks=[]
    for state in states:
        centers=np.array(state['centers_raw']);cost=np.linalg.norm((centers[:,None,:]-reference[None,:,:])/scale,axis=2)
        a,b=linear_sum_assignment(cost)
        assert np.array_equal(a,b),'Condition identities differ across folds: do not pool results'
        assert np.array_equal(cost.argmin(axis=1),np.arange(6))
        checks.append(float(np.diag(cost).max()))
    save(out/'condition_alignment.json',dict(passed=True,rule='lexicographic training centroids; Hungarian and nearest-centroid agreement',reference_centers=reference.tolist(),max_standardized_centroid_deviation=max(checks),states_checked=len(states)))
    rows=[];transition=[];rul=[]
    for (arch,seed),g in df.groupby(['architecture','seed']):
        assert not g.duplicated(['unit_number','end_cycle']).any()
        for cond,gg in g.groupby('condition'):
            rows.append(dict(architecture=arch,seed=int(seed),condition=f'C{int(cond)+1}',**aggregate(gg)))
            for lo,hi in [(0,25),(25,50),(50,75),(75,100),(100,126)]:
                q=gg[(gg.target>=lo)&(gg.target<hi)]
                if len(q):rul.append(dict(architecture=arch,seed=int(seed),condition=f'C{int(cond)+1}',rul_interval=f'[{lo},{hi})',**aggregate(q)))
        for flag,gg in g.groupby('last_step_transition'):
            transition.append(dict(architecture=arch,seed=int(seed),last_step_transition=bool(flag),**aggregate(gg)))
    rows=pd.DataFrame(rows);rows.to_csv(out/'condition_seed_scores.csv',index=False)
    pd.DataFrame(transition).to_csv(out/'transition_seed_scores.csv',index=False)
    pd.DataFrame(rul).to_csv(out/'condition_rul_strata.csv',index=False)
    summary=rows.groupby(['architecture','condition']).agg(motors=('motors','min'),windows=('windows','min'),rmse_mean=('rmse','mean'),rmse_std=('rmse','std'),mae_mean=('mae','mean'),mae_std=('mae','std'),bias_mean=('bias','mean')).reset_index()
    summary.to_csv(out/'condition_error_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,4))
    for arch,g in summary.groupby('architecture'):ax.errorbar(g.condition,g.rmse_mean,yerr=g.rmse_std.fillna(0),marker='o',capsize=3,label=arch)
    ax.set(xlabel='Endpoint operating condition',ylabel='Engine-balanced RMSE (cycles)',title='Outer predictions; mean and seed standard deviation');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'condition_errors.png',dpi=140);plt.close(fig)
    lines=['# FD004 — koşul bazlı dış hata analizi','',
        'Koşul, RUL tahmininin ait olduğu son çevrimden gelir. Önceki39çevrim aynı koşul varsayılmaz. K-Means yalnız ilgili dış eğitim motorlarına fit edilmiştir.',
        'Her tohumda dışfold tahminleri birleştirilir; her motor–koşulun MSE/MAE/bias değeri hesaplanıp motorlar eşit ağırlıklandırılır. RMSE motor MSE ortalamasının kareköküdür. Tohumlar ayrı hesaplanır; tablo beş tohumun ortalaması/standart sapmasıdır.',
        'Koşullar kaydedilmiş eğitim centroidleriyle eşleştirilerek doğrulanır. Koşul, RUL dağılımı ve geçiş etkileri birbirine karışabilir; koşul farkı nedensellik kanıtı değildir.',
        '| Model | Koşul | Motor | Pencere | RMSE | MAE | İşaretli hata |','|---|---|---:|---:|---:|---:|---:|']
    for r in summary.itertuples():lines.append(f'|{r.architecture}|{r.condition}|{r.motors}|{r.windows}|{r.rmse_mean:.3f} ± {r.rmse_std:.3f}|{r.mae_mean:.3f} ± {r.mae_std:.3f}|{r.bias_mean:.3f}|')
    lines+=['','Ayrıntılar: condition_seed_scores.csv, transition_seed_scores.csv, condition_rul_strata.csv. Az motor içeren altgruplar güçlü sonuç olarak yorumlanmamalı. Resmî test ve SHAP/LIME bu aşamada yok.','![Koşul hataları](../condition_errors.png)']
    (out/'reports/condition_errors.md').write_text('\n\n'.join(lines)+'\n')
