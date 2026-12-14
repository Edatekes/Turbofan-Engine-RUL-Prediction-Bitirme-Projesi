import ast,importlib.util,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('lstm4model',ROOT/'lstm_flatten/src/model.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(2)
def test_shapes_and_gradient():
 for arch in m.ARCHS:
  model=m.Model(arch)
  assert [(l.input_size,l.hidden_size,l.num_layers,l.bidirectional,l.dropout) for l in model.lstms]==[(14,16,1,False,0.),(16,32,1,False,0.),(32,16,1,False,0.)]
  x=torch.randn(3,40,14)
  assert model.features(x).shape==(3,40,16)
  out,alpha=model(x,return_pool_weights=True)
  assert out.shape==(3,)
  out.square().mean().backward()
  assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  if alpha is not None:
   assert alpha.shape==(3,40)
   torch.testing.assert_close(alpha.sum(1),torch.ones(3))
  model.eval();torch.testing.assert_close(model(x),model(x),rtol=0,atol=0)
def test_training_functions_unchanged():
 ref=ROOT.parents[3]/'04_cnn_attention/experiments/fd001/cnn_self_attention_last/src/experiment.py'
 def funcs(p):
  return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 original=funcs(ref)
 for a in m.ARCHS:
  copied=funcs(ROOT/a/'src/experiment.py')
  for name in original:
   if name!='setup':assert original[name]==copied[name],(a,name)
  assert {k:v for k,v in funcs(ROOT/a/'src/common.py').items() if k != 'data_path'} == {k:v for k,v in funcs(ref.parent/'common.py').items() if k != 'data_path'}
def test_no_future_input_in_backbone():
 model=m.Model(m.ARCHS[0]).eval();x=torch.randn(2,40,14);z=x.clone();z[:,20:]+=10
 torch.testing.assert_close(model.features(x)[:,:20],model.features(z)[:,:20],rtol=0,atol=0)
