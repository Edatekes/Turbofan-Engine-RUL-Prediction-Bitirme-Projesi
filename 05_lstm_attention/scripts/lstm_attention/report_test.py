"""Verify persisted official-test metrics and create a cross-model report."""
import os
os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/lstm-test-mpl')
import argparse,json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from notebook_io import publish_notebook, add_rebuild_option

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2]
ARCHS=['lstm_flatten','lstm_self_attention_flatten','lstm_self_attention_pooling','lstm_self_attention_last']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True,choices=['fd001','fd002','fd004']);add_rebuild_option(ap);a=ap.parse_args();out=R/'runs'/a.dataset;rows=[]
 for arch in ARCHS:
  d=out/arch/'official_test';v=json.loads((d/'verification.json').read_text());assert v['passed'] and v['new_training_runs']==0
  pred=pd.read_csv(d/'predictions.csv');scores=pd.read_csv(d/'model_scores.csv')
  for s in scores.itertuples():
   p=pred[(pred.seed==s.seed)&(pred.fold==s.fold)];p=p[p.is_final if s.scope=='official_last' else p.is_stride5]
   err=p.assign(sq=(p.prediction-p.target)**2,absolute=abs(p.prediction-p.target)).groupby('unit_number')[['sq','absolute']].mean()
   np.testing.assert_allclose([np.sqrt(err.sq.mean()),err.absolute.mean()],[s.engine_rmse,s.engine_mae],rtol=0,atol=1e-5)
   assert not p.duplicated(['unit_number','end_cycle']).any()
  if a.dataset!='fd001':
   for z in pd.read_csv(d/'condition_model_scores.csv').itertuples():
    q=pred[(pred.seed==z.seed)&(pred.fold==z.fold)&(pred.condition==z.condition)];q=q[q.is_final if z.scope=='official_last' else q.is_stride5]
    err=q.assign(sq=(q.prediction-q.target)**2,absolute=abs(q.prediction-q.target)).groupby('unit_number')[['sq','absolute']].mean()
    assert len(q)==z.windows and len(err)==z.motors
    np.testing.assert_allclose([np.sqrt(err.sq.mean()),err.absolute.mean()],[z.engine_rmse,z.engine_mae],rtol=0,atol=1e-5)
  expected=scores.groupby(['scope','seed'])[['engine_rmse','engine_mae','window_rmse','window_mae']].mean().reset_index()
  pd.testing.assert_frame_equal(expected,pd.read_csv(d/'seed_scores.csv'),check_exact=False,rtol=0,atol=1e-10)
  for row in pd.read_csv(d/'summary.csv').to_dict('records'):rows.append(dict(architecture=arch,**row))
 table=pd.DataFrame(rows);table.to_csv(out/'official_test_comparison.csv',index=False)
 lines=[f'# {a.dataset.upper()} — Dört LSTM deneyinin resmî test sonuçları','',
 'Daha önce eğitim verisinde seçilip eğitilen 25 model/deney doğrudan testte kullanıldı. Toplam100checkpoint, sıfır yeni eğitim. Testte ayar seçimi veya scaler fit yapılmadı.',
 'Ana tablo motor başına son gözlem tahminidir (official_last). RUL cap125 uygulanmıştır. Her seed için beş mevcut model skorunun ortalaması, ardından beş seed ortalaması ± örnek standart sapması verilir. Ensemble değildir. Fold modelleri bağımsız istatistiksel örnekler değildir.','',
 '| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |','|---|---:|---:|---:|---:|']
 for arch in ARCHS:
  g=table[table.architecture==arch].set_index('scope');last=g.loc['official_last'];stride=g.loc['stride5']
  fmt=lambda r,k:f'{r[k+"_mean"]:.3f} ± {r[k+"_std"]:.3f}'
  lines.append(f'|{arch}|{fmt(last,"rmse")}|{fmt(last,"mae")}|{fmt(stride,"rmse")}|{fmt(stride,"mae")}|')
 lines+=['','Stride5 ölçümü 40,45,50,... çevrimlerde biter; 40tan kısa motorları içermez. Official_last tüm test motorlarını içerir; kısa geçmişler ilk gözlem sola tekrarlanarak doldurulur. Padding kayıtları tahmin tablosunda bulunur. Ara çevrim hedefi resmî son RUL + gözlem uzunluğu − pencere bitişidir.','',
 'Model skorları, seed skorları, her pencerenin hedef/tahmini, test dosyası ve checkpoint SHA256 kayıtları her deneyin official_test klasöründedir. Teste bakarak eğitim protokolü değiştirilmedi. SHAP/LIME bu raporun parçası değildir.']
 if a.dataset!='fd001':
  condition_frames=[]
  for arch in ARCHS:
   q=pd.read_csv(out/arch/'official_test/condition_summary.csv');q['architecture']=arch;condition_frames.append(q)
  cd=pd.concat(condition_frames,ignore_index=True);cd.to_csv(out/'official_test_condition_comparison.csv',index=False)
  lines+=['','## Koşul bazlı test hataları','Koşul, tahmin edilen son çevrimin çalışma koşuludur. Her motor–koşulun MSEsi önce kendi pencerelerinde hesaplanır; motorlar eşit ağırlıklıdır. Her model ayrı ölçülür, fold skorları seed içinde ortalanır. K-Means merkezlerinin foldlar arası eşleşmesi doğrulanmıştır. Koşullarda motor sayıları ve RUL dağılımları farklı olabileceğinden farklar nedensel etki sayılmaz.','| Model | Koşul | Son gözlem RMSE | Son gözlem MAE |','|---|---|---:|---:|']
  for row in cd[cd.scope=='official_last'].itertuples():lines.append(f'|{row.architecture}|C{row.condition+1}|{row.rmse_mean:.3f} ± {row.rmse_std:.3f}|{row.mae_mean:.3f}|')
  populations=pd.concat([pd.read_csv(out/arch/'official_test/condition_model_scores.csv') for arch in ARCHS])
  population=populations[populations.scope=='official_last'].groupby('condition').agg(min_motors=('motors','min'),max_motors=('motors','max')).reset_index()
  lines+=['','| Son gözlem koşulu | Motor sayısı (modellerde min–max) |','|---|---:|']
  for row in population.itertuples():lines.append(f'|C{row.condition+1}|{row.min_motors}–{row.max_motors}|')
  fig,ax=plt.subplots(figsize=(9,4))
  for arch,g in cd[cd.scope=='official_last'].groupby('architecture'):ax.errorbar(g.condition+1,g.rmse_mean,yerr=g.rmse_std,marker='o',capsize=3,label=arch)
  ax.set(xlabel='Endpoint condition',ylabel='Official-last motor-balanced RMSE');ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'official_test_condition_errors.png',dpi=140);plt.close(fig)
 (out/'OFFICIAL_TEST_REPORT.md').write_text('\n'.join(('\n'+line if line.startswith('|') and (i==0 or not lines[i-1].startswith('|')) else line) for i,line in enumerate(lines))+'\n')
 last=table[table.scope=='official_last'];fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(4),last.rmse_mean,yerr=last.rmse_std,capsize=4);ax.set_xticks(range(4),['Flatten','SA + Flatten','SA + Pooling','SA + Last']);ax.set(ylabel='Official-last engine RMSE (cycles)',title=a.dataset.upper()+' — existing trained models');fig.tight_layout();fig.savefig(out/'official_test_comparison.png',dpi=140);plt.close(fig)
 cells=[{'cell_type':'markdown','metadata':{},'source':['# Official test results\n','No training is started.']},{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':["import pandas as pd\nfrom IPython.display import display, Image\ndisplay(pd.read_csv('official_test_comparison.csv'))\ndisplay(Image(filename='official_test_comparison.png'))"]}]
 publish_notebook(out/'OFFICIAL_TEST_RESULTS.ipynb', dict(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3'}},nbformat=4,nbformat_minor=4), rebuild=a.rebuild_notebook)
 (out/'official_test_report_verification.json').write_text(json.dumps(dict(passed=True,dataset=a.dataset,models=100,persisted_prediction_metrics_recomputed=True,condition_metrics_recomputed=a.dataset!='fd001',metric_tolerance_cycles=1e-5,seed_aggregates_verified=True),indent=2)+'\n')
 print(table.to_string(index=False))
if __name__=='__main__':main()
