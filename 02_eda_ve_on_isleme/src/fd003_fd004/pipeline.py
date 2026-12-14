"""Independent FD003/FD004 API; shared chronological utilities are read-only imports."""
from fd002.pipeline import (U,T,SENSORS,SETTINGS,ROOT,save_json,require_chronology,windows,
    ConditionPreprocessor as SixConditionPreprocessor,make_folds as base_folds)
from data_loader import load_data,DEFAULT_DATA_DIR,download_dataset,FILE_SHA256,file_digest
import numpy as np
import pandas as pd
import hashlib,json
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

class SingleConditionPreprocessor:
    def __init__(self,method='standard_zscore'):
        if method!='standard_zscore':raise ValueError(method)
        self.method=method
    def fit(self,train):
        require_chronology(train)
        self.engines=sorted(map(int,train[U].unique()));self.rows=len(train)
        self.scaler=StandardScaler().fit(train[SENSORS])
        self.condition_ranges=np.ptp(train[SENSORS].to_numpy(),axis=0)[None,:]
        self.constant_candidates=[s for j,s in enumerate(SENSORS) if self.condition_ranges[0,j]<=1e-10]
        self.centers=train[SETTINGS].mean().to_numpy()[None,:]
        self.fitted_input_sha256=hashlib.sha256(train[[U,T]+SETTINGS+SENSORS].to_numpy(float).tobytes()).hexdigest()
        return self
    def conditions(self,frame):return np.zeros(len(frame),dtype=int)
    def transform(self,frame):
        require_chronology(frame)
        out=frame.copy();out['condition']=0;out[SENSORS]=self.scaler.transform(frame[SENSORS])
        assert np.isfinite(out[SENSORS]).all().all()
        return out
    def state(self):
        return dict(method=self.method,fitted_engines=self.engines,fitted_rows=self.rows,
            fitted_input_sha256=self.fitted_input_sha256,mean=self.scaler.mean_.tolist(),
            scale=self.scaler.scale_.tolist(),variance=self.scaler.var_.tolist(),
            baseline_counts=[self.rows],sensor_order=SENSORS,centers_raw=self.centers.tolist(),
            condition_ranges=self.condition_ranges.tolist(),constant_within_every_condition_candidates=self.constant_candidates)
    @classmethod
    def from_state(cls,s):
        o=cls();o.engines=s['fitted_engines'];o.rows=s['fitted_rows'];o.fitted_input_sha256=s['fitted_input_sha256']
        o.scaler=StandardScaler();o.scaler.mean_=np.array(s['mean']);o.scaler.scale_=np.array(s['scale']);o.scaler.var_=np.array(s['variance'])
        o.scaler.n_features_in_=len(SENSORS);o.scaler.feature_names_in_=np.array(SENSORS,object);o.scaler.n_samples_seen_=o.rows
        o.centers=np.array(s['centers_raw']);o.condition_ranges=np.array(s['condition_ranges']);o.constant_candidates=s['constant_within_every_condition_candidates']
        return o

def processor(method):
    return SingleConditionPreprocessor(method) if method=='standard_zscore' else SixConditionPreprocessor(method)

def restore(state):
    return SingleConditionPreprocessor.from_state(state) if state['method']=='standard_zscore' else SixConditionPreprocessor.from_state(state)

def methods(subset):return ['standard_zscore'] if subset=='FD003' else ['condition_zscore','healthy_baseline']

def make_folds(train,subset):
    f=base_folds(train);f['subset']=subset;return f

def load_subset(subset,split='train',labels=True):
    if subset not in ['FD003','FD004']:raise ValueError(subset)
    frame=load_data(subset=subset,split=split)
    if labels:
        last=frame.groupby(U)[T].transform('max')
        if split=='train':rul=last-frame[T]
        else:
            p=DEFAULT_DATA_DIR/f'RUL_{subset}.txt'
            if not p.exists():download_dataset(DEFAULT_DATA_DIR,[f'RUL_{subset}.txt'])
            assert file_digest(p)==FILE_SHA256[p.name]
            offsets=np.loadtxt(p,dtype=float).reshape(-1)
            ids=sorted(frame[U].unique())
            assert ids==list(range(1,len(ids)+1)) and len(offsets)==len(ids)
            assert np.isfinite(offsets).all() and (offsets>=0).all() and (offsets==np.floor(offsets)).all()
            rul=last-frame[T]+frame[U].map(dict(zip(ids,offsets)))
        frame['RUL_raw']=rul.astype(int);frame['RUL_125']=np.minimum(rul,125).astype(int)
    return frame


def prepare_split(train,training_engines,validation_engines,method,sensors=None):
    if set(training_engines)&set(validation_engines):raise ValueError('Engine leakage')
    if not set(training_engines+validation_engines)<=set(train[U]):raise ValueError('Unknown engine')
    a=train[train[U].isin(training_engines)].copy();b=train[train[U].isin(validation_engines)].copy()
    p=processor(method).fit(a)
    return p,windows(p.transform(a),sensors=sensors),windows(p.transform(b),sensors=sensors)
