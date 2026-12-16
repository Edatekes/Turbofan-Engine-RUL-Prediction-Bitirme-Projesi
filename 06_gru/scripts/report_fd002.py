import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/fd002-gru-mpl')
import train_fd002 as g
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

from paths import result_dir

def main(dataset='fd002'):
    out=result_dir(dataset)
    from official_test import check_output
    check_output(out)
    selected=json.loads((out/'selected_models.json').read_text());history=[];diagnostics=[];sels=[]
    for r in selected:
        base=out/f'seed_{r["seed"]}'/f'fold_{r["fold"]}'
        sels.append(dict(seed=r['seed'],fold=r['fold'],candidate=r['candidate'],**r['recipe'],refit_epochs=r['refit_epochs'],
            train_rmse=r['training_stride5']['engine_rmse'],outer_rmse=r['evaluation']['engine_rmse'],
            outer_minus_train=r['evaluation']['engine_rmse']-r['training_stride5']['engine_rmse']))
        for inner in range(1,4):
          for ci in range(1,9):
            folder=base/f'inner_{inner}'/f'candidate_{ci}';h=pd.read_csv(folder/'history.csv');res=json.loads((folder/'result.json').read_text())
            details=dict(seed=r['seed'],fold=r['fold'],inner=inner,candidate=ci,selected=ci==r['candidate'],**res['recipe'])
            history.append(h.assign(**details));best=h.iloc[res['best_epoch']-1];last=h.iloc[-1]
            diagnostics.append(dict(**details,training_rmse=best.training_rmse,validation_rmse=best.validation_rmse,
                gap=best.validation_rmse-best.training_rmse,best_epoch=res['best_epoch'],epochs_run=len(h),seconds=res['seconds'],
                degradation=last.validation_rmse-best.validation_rmse,
                late_overfit=bool(last.training_rmse<best.training_rmse and last.validation_rmse>best.validation_rmse+.05)))
    hist=pd.concat(history,ignore_index=True);diag=pd.DataFrame(diagnostics);ds=diag[diag.selected]
    hist.to_csv(out/'all_epoch_rmse.csv',index=False);diag.to_csv(out/'all_candidate_diagnostics.csv',index=False)
    ds.to_csv(out/'selected_inner_diagnostics.csv',index=False);pd.DataFrame(sels).to_csv(out/'selection_summary.csv',index=False)
    oldfile=out.parent/'fd001/oof_predictions.csv'
    if dataset == 'fd002' and oldfile.is_file():
        old=pd.read_csv(oldfile)
        old=old[(old.end_cycle-40)%5==0]
        assert len(old)==3386*5
        records=[dict(seed=int(seed),**g.scores(v.target.to_numpy(),v.prediction.to_numpy(),v.unit_number.to_numpy())) for seed,v in old.groupby('seed')]
        oldtable=pd.DataFrame(records);oldtable.to_csv(out/'fd001_gru_rescored_stride5.csv',index=False)
        new=pd.read_csv(out/'seed_scores.csv');combined=pd.concat([oldtable.assign(dataset='FD001',engines=100,windows=3386),new.assign(dataset='FD002',engines=260,windows=8818)],ignore_index=True)
        combined.to_csv(out/'dataset_comparison.csv',index=False)
        g.save(out/'comparison_source_hashes.json',{str(oldfile.relative_to(out.parent)):g.digest(oldfile)})
    for seed in g.SEEDS:
        fig,axes=plt.subplots(3,5,figsize=(18,9),sharey=True)
        for fold in range(1,6):
          for inner in range(1,4):
            h=hist[(hist.seed==seed)&(hist.fold==fold)&(hist.inner==inner)&hist.selected];ax=axes[inner-1,fold-1]
            ax.plot(h.epoch,h.training_rmse,label='Train stride5');ax.plot(h.epoch,h.validation_rmse,label='Validation stride5')
            ax.axvline(h.loc[h.validation_rmse.idxmin(),'epoch'],ls='--',color='gray');ax.set_title(f'Outer{fold}/Inner{inner}');ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        axes[0,0].set_ylabel('Engine-balanced RMSE, cycles');axes[0,-1].legend(fontsize=7)
        fig.suptitle(f'{dataset.upper()} GRU — selected inner models — seed{seed}');fig.tight_layout();fig.savefig(out/f'learning_curves_{seed}.png',dpi=130);plt.close(fig)
    metrics=json.loads((out/'summary.json').read_text())['metrics']
    summary=dict(selected_inner_training_rmse=float(ds.training_rmse.mean()),selected_inner_validation_rmse=float(ds.validation_rmse.mean()),
        selected_gap=float(ds.gap.mean()),selected_best_to_last_degradation=float(ds.degradation.mean()),late_overfit_count=int(ds.late_overfit.sum()),
        selected_inner_count=len(ds),max_epoch_count_all=int((diag.epochs_run==100).sum()),max_epoch_count_selected=int((ds.epochs_run==100).sum()),
        best_epoch100_selected=int((ds.best_epoch==100).sum()),refit_epoch_min=min(r['refit_epochs'] for r in selected),refit_epoch_max=max(r['refit_epochs'] for r in selected))
    g.save(out/'overfitting_summary.json',summary)

if __name__=='__main__':main()
