"""Aggregate only fully verified experiments; no training or model selection."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path)
OUT=parser.parse_args().out or ROOT/'results/fd001/lstm_attention_163216'
ARCHS=['lstm_flatten','lstm_self_attention_flatten','lstm_self_attention_pooling','lstm_self_attention_last']
def main():
 rows=[]
 for a in ARCHS:
  p=OUT/a;v=json.loads((p/'verification.json').read_text())
  assert v['passed'] and v['checkpoints_reloaded']==175 and v['failed_inner']==0 and v['refits']==25
  s=json.loads((p/'summary.json').read_text())[0];rows.append(s)
 table=pd.DataFrame(rows);table.to_csv(OUT/'comparison.csv',index=False)
 refs=[]
 for n in ['cnn_attention_comparison','cnn_self_attention_last']:
  refs+=json.loads((ROOT.parent/'04_cnn_attention/results/fd001'/n/'summary.json').read_text())
 lines=['# FD001: LSTM 16→32→16 ve CNN referansı','',
 'Aynı sensörler, motor bölmeleri, beş eğitim tohumu, stride5 ve eğitim protokolü. LSTM omurgası dışında dört eşleşen okuma başlığı korunmuştur. Sonuçlar resmî test değil, dış motor çapraz doğrulama sonuçlarıdır.','',
 '| LSTM deney | Motor dengeli RMSE | MAE | İç train RMSE | İç val RMSE | Gap | CNN RMSE |',
 '|---|---:|---:|---:|---:|---:|---:|']
 for s in rows:
  ref=next(v for v in refs if v['architecture']==s['architecture'].replace('lstm_','cnn_',1))
  lines.append(f"| {s['architecture']} | {s['rmse_mean']:.3f} ± {s['rmse_std']:.3f} | {s['mae_mean']:.3f} ± {s['mae_std']:.3f} | {s['training_rmse']:.3f} | {s['validation_rmse']:.3f} | {s['gap']:.3f} | {ref['rmse_mean']:.3f} ± {ref['rmse_std']:.3f} |")
 lines+=['','İlk üç CNN Colab CPU/Python3.13.18, son-konum CNN ve yeni LSTMler yerel CPU/Python3.12.14 ortamında çalıştı. PyTorch2.6.0+cpu ve NumPy2.2.6 aynıdır; donanım ve Python sürümleri birebir aynı değildir.','',
 '± beş tohumun örnek standart sapmasıdır; güven aralığı değildir. İç gap, seçilen 75 iç checkpoint’in validation RMSE − train RMSE ortalamasıdır. Dış hata ve öğrenme eğrileriyle birlikte yorumlanmalıdır.','',
 'Flatten başlığı 640, pooling/son konum başlığı 16 girdi alır. Bu nedenle fark yalnız attention değil, toplama şekli ve parametre sayısını da içerir. Aynı veri üzerinde tekrarlı araştırma nedeniyle dış skorla seçilen en iyi mimari için bağımsız nihai test iddiası yoktur.','',
 'Bu deneyde en düşük dış RMSE sade LSTM+Flatten, en düşük MAE self-attention+son konum modelindedir. Attention eklemek sade LSTMden daha düşük RMSE sağlamadı. Pooling hem dış RMSE hem iç gap açısından diğer üç varyanttan daha zayıf kaldı. Dört LSTM de karşılık gelen CNN referansından daha düşük ortalama dış RMSE verdi; bu farklardan istatistiksel anlamlılık sonucu çıkarılmadı.','',
 'Erken durdurma seçilen tüm iç koşularda devreye girdi. İç gap yaklaşık 1.16–2.06 çevrimdir; pozitif gap ve en iyi epoch sonrası kötüleşme devam ettiğinden overfitting tamamen çözüldü denemez.','',
 'Her deneyde 150 iç eğitim ve 25 yeniden eğitim tamamlanmış, 175 checkpoint tekrar yüklenmiş; seçim, erken durdurma, scaler ve dış tahminler yeniden hesaplanmıştır. Toplam 700 checkpoint doğrulanmıştır. Resmî test ve önceki deneyler değiştirilmemiştir.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print(table.to_string(index=False))
if __name__=='__main__':main()
