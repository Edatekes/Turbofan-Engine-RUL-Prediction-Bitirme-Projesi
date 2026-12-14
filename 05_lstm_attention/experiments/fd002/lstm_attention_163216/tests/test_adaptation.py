import ast,importlib.util,sys,json
from pathlib import Path
import torch,numpy as np
R=Path(__file__).resolve().parents[4];ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lstm_flatten/src'))
import common as c
from model import Model,ARCHS
import experiment as e
torch.set_num_threads(2)
def test_architecture_and_gradient():
 for a in ARCHS:
  m=Model(a);assert [(l.input_size,l.hidden_size) for l in m.lstms]==[(17,16),(16,32),(32,16)]
  x=torch.randn(2,40,17);assert m.features(x).shape==(2,40,16);m(x).sum().backward()
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
def test_fit_and_selection_preserved():
 def functions(p):return {n.name:ast.dump(n) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 f=functions(R/'experiments/fd001/lstm_attention_163216/lstm_flatten/src/experiment.py');g=functions(ROOT/'lstm_flatten/src/experiment.py')
 for n in f:
  if n not in ['setup','run']:assert f[n]==g[n],n
 for a in ARCHS:
  assert (ROOT/a/'config/folds.json').read_bytes()==(R.parent/'04_cnn_attention/experiments/fd002/cnn_attention_4model/config/folds.json').read_bytes()
def test_train_only_condition_scaler_and_roundtrip():
 from condition_preprocessing import ConditionPreprocessor
 raw,x,meta,folds=c.load_data();i=folds['folds'][0]['inner_folds'][0];ids=i['training_engines'];df=c.raw_frame(raw)
 assert raw.shape==(53759,26) and len(np.unique(raw[:,0]))==260
 assert not set(ids)&set(i['validation_engines'])
 prep=ConditionPreprocessor().fit(df[df.unit_number.isin(ids)]);state=prep.state()
 assert state['fitted_engines']==sorted(ids)
 transformed=prep.transform(df);restored=ConditionPreprocessor.from_state(state).transform(df)
 np.testing.assert_array_equal(transformed.values,restored.values)
 assert transformed[['unit_number','time_in_cycles']].equals(df[['unit_number','time_in_cycles']])
 assert state['fitted_rows']==len(df[df.unit_number.isin(ids)])
