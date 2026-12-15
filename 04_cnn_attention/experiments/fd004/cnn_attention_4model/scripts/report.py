import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from notebook_io import publish_notebook


def report(out, *, rebuild_notebook=False):
    out=Path(out);assert json.loads((out/'verification.json').read_text())['passed']
    selected=json.loads((out/'selected_models.json').read_text())
    frames=[];epoch_rows=[];diagnostics=[];refitrows=[]
    for r in selected:
        c={k:r[k] for k in ['id','architecture','lr']};p=base(out,r['seed'],r['fold'],c)/'refit'
        frames.append(pd.read_csv(p/'outer_predictions.csv'))
        metrics=json.loads((p/'checkpoint_metrics.json').read_text())['training']
        outer=json.loads((p/'outer_metrics.json').read_text())
        refitrows.append(dict(seed=r['seed'],fold=r['fold'],architecture=r['architecture'],training_rmse=metrics['engine_rmse'],
             outer_rmse=outer['engine_rmse'],outer_minus_train=outer['engine_rmse']-metrics['engine_rmse']))
    for p in out.glob('seed_*/fold_*/*/inner_*/result.json'):
        rr=json.loads(p.read_text());ident=rr['identity'];c=ident['candidate'];seed=ident['seed'];fold=int(p.parents[2].name.split('_')[1]);inner=int(p.parent.name.split('_')[1])
        h=pd.read_csv(p.parent/'history.csv');best=h.iloc[rr['best_epoch']-1];last=h.iloc[-1]
        chosen=any(r['seed']==seed and r['fold']==fold and r['id']==c['id'] for r in selected)
        diagnostics.append(dict(seed=seed,fold=fold,inner=inner,**c,selected=chosen,
            training_rmse=best.training_rmse,validation_rmse=best.validation_rmse,gap=best.validation_rmse-best.training_rmse,
            best_epoch=rr['best_epoch'],last_epoch=len(h),best_to_last_degradation=last.validation_rmse-best.validation_rmse,
            late_overfit=bool(last.training_rmse<best.training_rmse and last.validation_rmse-best.validation_rmse>.05),
            stopped_early=rr['stopped_early'],seconds=rr['seconds']))
        for k,v in dict(seed=seed,fold=fold,inner=inner,**c,selected=chosen).items():h[k]=v
        epoch_rows.append(h)
    predictions=pd.concat(frames,ignore_index=True);predictions.to_csv(out/'outer_predictions.csv',index=False)
    sd=[]
    for (a,seed),g in predictions.groupby(['architecture','seed']):
        assert not g.duplicated(['unit_number','end_cycle']).any()
        sd.append(dict(architecture=a,seed=int(seed),**scores(g.target.to_numpy(),g.prediction.to_numpy(),g.unit_number.to_numpy())))
    ss=pd.DataFrame(sd);ss.to_csv(out/'seed_scores.csv',index=False)
    allh=pd.concat(epoch_rows,ignore_index=True);allh.to_csv(out/'all_epoch_metrics.csv',index=False)
    di=pd.DataFrame(diagnostics);di.to_csv(out/'inner_diagnostics.csv',index=False)
    di[di.selected].to_csv(out/'selected_inner_diagnostics.csv',index=False)
    pd.DataFrame(refitrows).to_csv(out/'refit_diagnostics.csv',index=False)
    summary=[]
    for a in ARCHS:
        g=ss[ss.architecture==a];d=di[(di.architecture==a)&di.selected]
        summary.append(dict(architecture=a,rmse_mean=float(g.engine_rmse.mean()),rmse_std=float(g.engine_rmse.std()) if len(g)>1 else 0.,
            mae_mean=float(g.engine_mae.mean()),mae_std=float(g.engine_mae.std()) if len(g)>1 else 0.,
            training_rmse=float(d.training_rmse.mean()),validation_rmse=float(d.validation_rmse.mean()),
            gap=float(d.gap.mean()),degradation=float(d.best_to_last_degradation.mean()),
            late_overfit=int(d.late_overfit.sum()),selected_inner=len(d),early_stopped=int(d.stopped_early.sum())))
        for seed in SEEDS:
            fig,axs=plt.subplots(5,3,figsize=(12,15),sharex=False)
            for fold in range(1,6):
                for inner in range(1,4):
                    hh=allh[(allh.architecture==a)&(allh.seed==seed)&(allh.fold==fold)&(allh.inner==inner)&allh.selected]
                    ax=axs[fold-1,inner-1];ax.plot(hh.epoch,hh.training_rmse,label='Train stride5');ax.plot(hh.epoch,hh.validation_rmse,label='Validation stride5')
                    ax.set_title(f'Outer {fold}, inner {inner}');ax.set_ylabel('RMSE cycles');ax.set_xlabel('Epoch');ax.legend(fontsize=7)
            fig.suptitle(f'{a} — seed {seed} — selected LR checkpoints');fig.tight_layout();fig.savefig(out/f'learning_curves_{a}_{seed}.png',dpi=120);plt.close(fig)
    table=pd.DataFrame(summary);table.to_csv(out/'overfitting_summary.csv',index=False);save(out/'summary.json',summary)
    lines=['# CNN / Self-attention karşılaştırması','',
        'Beş tohum, dış 5-fold / iç 3-fold. Her mimarinin LR ve epoch seçimi yalnız iç motorlardan yapıldı.',
        'Tüm eğitim, iç doğrulama ve dış değerlendirme pencereleri stride5. RMSE/MAE gerçek RUL çevrim biriminde ve motor dengeli.',
        '± değerleri beş tohumun örnek standart sapması; bağımsız motor örneklemleri veya güven aralıkları değildir.','',
        '| Model | Dış RMSE | Dış MAE | İç train | İç validation | Gap | Best-to-last artış |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        lines.append(f'| {s["architecture"]} | {s["rmse_mean"]:.3f} ± {s["rmse_std"]:.3f} | {s["mae_mean"]:.3f} ± {s["mae_std"]:.3f} | {s["training_rmse"]:.3f} | {s["validation_rmse"]:.3f} | {s["gap"]:.3f} | {s["degradation"]:.3f} |')
    lines+=['','## Yorum sınırları',
        '- Gap tek başına overfitting şiddeti değildir; dış hata, doğrulama eğrileri ve eğitim hatası birlikte yorumlanmalıdır.',
        '- Attention modellerinde residual/LayerNorm da eklenir. Pooling ve son-konum modellerinde başlık 640 yerine16girdi alır: kapasite ve toplama yöntemi birlikte değişir.',
        '- Son refit modellerinde doğrulama kullanılmaz; bu grafikler seçilen iç eğitimlere aittir.',
        '- Eski stride1 sonuçları doğrudan bu stride5 skorlarıyla karşılaştırılmaz.',
        '- FD004 üzerinde önceki araştırma kararları vardır; resmî test kullanılmadı. Dış skorla seçilmiş mimari için yeni tarafsız nihai skor iddiası yoktur.',
        f'- Negatif tahmin: {int((predictions.prediction<0).sum())}; 125 üstü: {int((predictions.prediction>125).sum())}. Kırpma yok.',
        '', '## Kaynaklar', 'protocol.json, model_architecture.json, optimizer_config.json, verification.json ve tüm checkpoint/ölçekleyici kayıtları aynı sonuç klasöründedir.']
    reports=out/'reports';reports.mkdir(exist_ok=True);(reports/'cnn_attention_comparison.md').write_text('\n'.join(lines)+'\n')
    # Result-view notebook does not launch training.
    cells=[dict(cell_type='markdown',metadata={},source=['# CNN attention sonuçları\n','Bu notebook sonuç klasöründe açılır; eğitim başlatmaz.']),
           dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=["from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\np=Path.cwd()\nif not (p/'summary.json').exists(): p=p.parent\ndisplay(pd.read_csv(p/'overfitting_summary.csv'))\ndisplay(pd.read_csv(p/'seed_scores.csv'))\n"]),
           dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=["for f in sorted(p.glob('learning_curves_*.png')):\n    display(Image(filename=str(f)))\n"])]
    publish_notebook(out/'RESULTS.ipynb',dict(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},nbformat=4,nbformat_minor=4), rebuild=rebuild_notebook)
    from condition_report import condition_report
    condition_report(out)
    print(table.to_string(index=False),flush=True)
