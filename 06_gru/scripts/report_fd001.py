import sys,json,os,platform
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/yeni-gru-mpl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import torch,sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_fd001 import OUT,ROOT,SEEDS
from common import save,scores
from official_test import check_output
check_output(OUT)
selected=json.loads((OUT/'selected_models.json').read_text())
summary=json.loads((OUT/'summary.json').read_text())
oof=pd.read_csv(OUT/'oof_predictions.csv')
rows=[];inner=[];all_history=[];candidates=[]
for r in selected:
    base=OUT/f"seed_{r['seed']}"/f"fold_{r['fold']}"
    rows.append(dict(seed=r['seed'],fold=r['fold'],candidate=r['candidate'],**r['recipe'],refit_epochs=r['refit_epochs'],refit_steps=r['refit_steps'],
        mean_inner_rmse=r['mean_inner_rmse'],train_stride1=r['training_stride1']['engine_rmse'],outer=r['evaluation']['engine_rmse'],outer_gap=r['evaluation']['engine_rmse']-r['training_stride1']['engine_rmse']))
    for i in range(1,4):
        for ci in range(1,9):
            folder=base/f'inner_{i}'/f'candidate_{ci}'
            h=pd.read_csv(folder/'history.csv');res=json.loads((folder/'result.json').read_text())
            all_history.append(h.assign(seed=r['seed'],fold=r['fold'],inner=i,candidate=ci,**res['recipe']))
            b=h.loc[h.validation_rmse.idxmin()]
            record=dict(seed=r['seed'],fold=r['fold'],inner=i,candidate=ci,**res['recipe'],best_epoch=int(b.epoch),epochs_run=len(h),train_rmse=b.training_rmse,
                validation_rmse=b.validation_rmse,gap=b.validation_rmse-b.training_rmse,late_validation_rise=h.iloc[-1].validation_rmse-b.validation_rmse,
                late_overfit_indicator=bool(h.iloc[-1].training_rmse<b.training_rmse and h.iloc[-1].validation_rmse>b.validation_rmse+.05))
            candidates.append(record)
            if ci==r['candidate']:inner.append(record)
sel=pd.DataFrame(rows);diag=pd.DataFrame(inner);all_candidates=pd.DataFrame(candidates)
sel.to_csv(OUT/'selection_summary.csv',index=False);diag.to_csv(OUT/'selected_inner_diagnostics.csv',index=False)
all_candidates.to_csv(OUT/'all_candidate_diagnostics.csv',index=False)
pd.concat(all_history,ignore_index=True).to_csv(OUT/'all_epoch_rmse.csv',index=False)
for seed in SEEDS:
    fig,axes=plt.subplots(3,5,figsize=(18,9),sharey=True)
    for col,r in enumerate([r for r in selected if r['seed']==seed]):
        for i in range(1,4):
            h=pd.read_csv(OUT/f'seed_{seed}'/f"fold_{r['fold']}"/f'inner_{i}'/f"candidate_{r['candidate']}"/'history.csv')
            ax=axes[i-1,col];ax.plot(h.epoch,h.training_rmse,label='Training (stride 5)');ax.plot(h.epoch,h.validation_rmse,label='Validation (stride 1)')
            ax.axvline(int(h.loc[h.validation_rmse.idxmin(),'epoch']),color='gray',ls='--')
            ax.set_title(f"Outer {r['fold']} / inner {i}");ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    axes[0,0].set_ylabel('Engine-balanced RMSE');axes[0,-1].legend(fontsize=7)
    fig.suptitle(f'GRU selected inner candidates — seed {seed}');fig.tight_layout();fig.savefig(OUT/f'learning_curves_{seed}.png',dpi=130);plt.close(fig)
bands=[]
for seed,g in oof.groupby('seed'):
    for lo,hi,label in [(0,30,'0–30'),(31,80,'31–80'),(81,124,'81–124'),(125,10000,'125+')]:
        part=g[g.raw_RUL.between(lo,hi)]
        bands.append(dict(seed=int(seed),raw_rul_band=label,**scores(part.target.to_numpy(),part.prediction.to_numpy(),part.unit_number.to_numpy())))
pd.DataFrame(bands).to_csv(OUT/'rul_band_scores.csv',index=False)
