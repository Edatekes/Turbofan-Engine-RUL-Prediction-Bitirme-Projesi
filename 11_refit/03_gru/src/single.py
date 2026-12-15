import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import digest, predict, save, scores, weights
from fd001_preprocessing import FEATURES
from model import GRURegressor, optimizer_groups
from sklearn.preprocessing import StandardScaler

CFG = {"max_epochs": 100}
OUT = Path(__file__).resolve().parents[2] / "runs"


def train_mask(meta, engines):
    """Every fifth eligible endpoint, independently anchored at cycle40 per motor."""
    return (meta.unit_number.isin(engines) & ((meta.end_cycle - 40) % 5 == 0)).to_numpy()


def scaled(raw, x, engines, folder):
    rows = raw.loc[raw.unit_number.isin(engines), FEATURES].to_numpy()
    scaler = StandardScaler().fit(rows)
    save(
        folder / "scaler.json",
        dict(
            fitted_engines=engines,
            fitted_rows=len(rows),
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            variance=scaler.var_.tolist(),
        ),
    )
    return scaler.transform(x.reshape(-1, 14)).reshape(x.shape).astype(np.float32)


def fit(recipe, seed, x, y, units, tr, va, folder, epochs=None):
    done = folder / "result.json"
    if done.exists():
        r = json.loads(done.read_text())
        for n, h in r["files"].items():
            assert digest(folder / n) == h
        return r
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GRURegressor(14, recipe)
    optimizer = torch.optim.AdamW(
        optimizer_groups(model, recipe["weight_decay"]), lr=0.001, betas=(0.9, 0.999), eps=1e-8
    )
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x[tr]), torch.from_numpy(y[tr] / 125), torch.from_numpy(weights(units[tr]))
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    best = anchor = float("inf")
    waiting = 0
    best_epoch = 0
    best_steps = 0
    state = None
    steps = 0
    history = []
    start = time.monotonic()
    for epoch in range(1, (epochs if epochs is not None else 100) + 1):
        model.train()
        for xb, yb, wb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = (wb * (model(xb) - yb).square()).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        train = scores(y[tr], predict(model, x[tr]), units[tr])["engine_rmse"]
        row = dict(epoch=epoch, optimizer_steps=steps, training_rmse=train)
        if va is not None:
            val = scores(y[va], predict(model, x[va]), units[va])["engine_rmse"]
            row["validation_rmse"] = val
            if not np.isfinite(val):
                raise ValueError("Nonfinite validation score")
            if val < best:
                best = val
                best_epoch = epoch
                best_steps = steps
                state = copy.deepcopy(model.state_dict())
            if anchor - val >= 0.05:
                anchor = val
                waiting = 0
            else:
                waiting += 1
        history.append(row)
        if va is not None and waiting >= 12:
            break
    if va is None:
        state = model.state_dict()
        best_epoch = epoch
        best_steps = steps
    torch.save(state, folder / "weights.pt")
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    r = dict(
        recipe=recipe,
        seed=seed,
        best_epoch=best_epoch,
        epochs_run=epoch,
        optimizer_steps=steps,
        checkpoint_steps=best_steps,
        training_windows=int(tr.sum()),
        training_engines=sorted(np.unique(units[tr]).tolist()),
        inner_rmse=best if va is not None else None,
        seconds=time.monotonic() - start,
        files={n: digest(folder / n) for n in ["weights.pt", "history.csv"]},
    )
    save(done, r)
    return r
