import json,hashlib
import numpy as np
import torch
def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def weights(units):
    _,idx,n=np.unique(units,return_inverse=True,return_counts=True)
    return (len(units)/(len(n)*n[idx])).astype(np.float32)

def scores(y,p,units):
    e=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    mse=[np.mean(e[units==u]**2) for u in np.unique(units)]
    mae=[np.mean(abs(e[units==u])) for u in np.unique(units)]
    return dict(engine_rmse=float(np.sqrt(np.mean(mse))),engine_mae=float(np.mean(mae)),
                window_rmse=float(np.sqrt(np.mean(e**2))),window_mae=float(np.mean(abs(e))))

@torch.no_grad()
def predict(model,x):
    model.eval()
    return np.concatenate([model(torch.from_numpy(x[i:i+128])).numpy()*125 for i in range(0,len(x),128)])

SEEDS = [101, 211, 307, 1001, 2030]
CANDIDATES = [dict(width=w, dropout=p, weight_decay=d)
              for w in [16, 32] for p in [.1, .3] for d in [.0001, .001]]
