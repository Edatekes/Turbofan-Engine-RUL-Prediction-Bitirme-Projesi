"""Sürekli öğrenme 2 için bağımsız FD002 ölçekleme kontrolü."""
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

protocol = Path(__file__).resolve().parents[3] / "sürekli_ögrenme2/01_temel_yontemler/config/protocol.json"
COLS = np.array(json.loads(protocol.read_text(encoding="utf-8"))["sensors"]) + 4


def fit_condition(r,train_ids):
 z=r[np.isin(r[:,0],train_ids)];op=StandardScaler().fit(z[:,2:5]);k=KMeans(n_clusters=6,n_init=20,random_state=42).fit(op.transform(z[:,2:5]))
 rawcenters=op.inverse_transform(k.cluster_centers_);order=np.lexsort((rawcenters[:,2],rawcenters[:,1],rawcenters[:,0]));centers=k.cluster_centers_[order]
 # Saved canonical centers are sufficient for deterministic prediction.
 c=np.argmin(((op.transform(z[:,2:5])[:,None,:]-centers[None,:,:])**2).sum(2),axis=1)
 norms={}
 for i in range(6):
  vals=z[c==i][:,COLS];assert len(vals)>0
  s=StandardScaler().fit(vals)
  norms[str(i)]=dict(mean=s.mean_.tolist(),scale=s.scale_.tolist(),variance=s.var_.tolist(),rows=len(vals))
 return dict(training_engines=sorted(train_ids),op_mean=op.mean_.tolist(),op_scale=op.scale_.tolist(),centers=centers.tolist(),raw_centers=rawcenters[order].tolist(),sensors=norms,random_state=42,n_init=20)
