import importlib.util
from pathlib import Path
import numpy as np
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
