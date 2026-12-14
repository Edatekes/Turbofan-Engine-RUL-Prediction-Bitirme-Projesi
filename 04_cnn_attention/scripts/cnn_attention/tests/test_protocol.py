import importlib.util,sys,ast
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
p=Path(__file__).resolve().parents[1]/'official_test.py';s=importlib.util.spec_from_file_location('testwindow',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_targets_chronology_and_short_history():
 raw=np.zeros((50,26));raw[:43,0]=1;raw[43:,0]=2;raw[:43,1]=np.arange(1,44);raw[43:,1]=np.arange(1,8)
 values=raw[:,1,None].repeat(14,axis=1)
 x,df=m.windows(raw,np.array([10.,5.]),values,np.zeros(50,int))
 assert list(df.end_cycle)==[40,43,7]
 assert list(df.target)==[13,10,5]
 assert list(df.is_stride5)==[True,False,False]
 assert list(df.is_final)==[False,True,True]
 assert list(df.left_padding)==[0,0,33]
 np.testing.assert_array_equal(x[0,:,0],np.arange(1,41))
 np.testing.assert_array_equal(x[1,:,0],np.arange(4,44))
 np.testing.assert_array_equal(x[2,-7:,0],np.arange(1,8))
 assert (x[2,:33]==1).all()

def test_window_protocol_matches_archived_definition():
    import hashlib
    tree = ast.parse(p.read_text())
    window_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'windows')
    assert hashlib.sha256(ast.dump(window_fn).encode()).hexdigest() == 'fc064cef45bd6337c58ddcaaad6af747e3c6e211c419bf9e884a87e63f561764'

def test_explicit_dataset_architecture_mapping():
    from layout import experiment_name,training_dir,ARCHS,DATASETS
    assert experiment_name('fd001',ARCHS[0])=='cnn_attention_comparison'
    assert experiment_name('fd001',ARCHS[3])=='cnn_self_attention_last'
    for ds in DATASETS:
        for a in ARCHS:assert training_dir(ds,a).parent.name==ds
    import pytest
    with pytest.raises(ValueError):experiment_name('fd003',ARCHS[0])
