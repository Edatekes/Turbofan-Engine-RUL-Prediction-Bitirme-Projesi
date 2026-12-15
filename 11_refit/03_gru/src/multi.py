import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import digest, predict, save, scores, weights
from model import GRURegressor, optimizer_groups

CFG = {"max_epochs": 100}
OUT = Path(__file__).resolve().parents[2] / "runs"


def checkpoint(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fit(recipe, seed, x, y, units, tr, va, folder, epochs=None, interrupt_after=None):
    done = folder / "result.json"
    if done.exists():
        r = json.loads(done.read_text())
        for n, h in r["files"].items():
            assert digest(folder / n) == h
        assert r["recipe"] == recipe and r["seed"] == seed
        return r
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GRURegressor(x.shape[-1], recipe)
    opt = torch.optim.AdamW(
        optimizer_groups(model, recipe["weight_decay"]), lr=0.001, betas=(0.9, 0.999), eps=1e-8
    )
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x[tr]), torch.from_numpy(y[tr] / 125), torch.from_numpy(weights(units[tr]))
    )
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, generator=gen)
    best = anchor = float("inf")
    waiting = 0
    best_epoch = 0
    best_steps = 0
    state = None
    steps = 0
    history = []
    elapsed = 0.0
    resume = folder / "resume.pt"
    budget = epochs if epochs is not None else CFG["max_epochs"]
    if resume.exists():
        r = torch.load(resume, map_location="cpu", weights_only=False)
        assert r["recipe"] == recipe and r["seed"] == seed and r["budget"] == budget
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["optimizer"])
        best, anchor, waiting, best_epoch, best_steps, state, steps, history, elapsed = [
            r[k]
            for k in [
                "best",
                "anchor",
                "waiting",
                "best_epoch",
                "best_steps",
                "state",
                "steps",
                "history",
                "elapsed",
            ]
        ]
        random.setstate(r["random"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        gen.set_state(r["generator"])
    start = time.monotonic()
    for epoch in range(len(history) + 1, budget + 1):
        if va is not None and waiting >= 12:
            break
        model.train()
        for xb, yb, wb in loader:
            opt.zero_grad(set_to_none=True)
            loss = (wb * (model(xb) - yb).square()).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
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
        checkpoint(
            resume,
            dict(
                recipe=recipe,
                seed=seed,
                budget=budget,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                best=best,
                anchor=anchor,
                waiting=waiting,
                best_epoch=best_epoch,
                best_steps=best_steps,
                state=state,
                steps=steps,
                history=history,
                elapsed=elapsed + time.monotonic() - start,
                random=random.getstate(),
                numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                generator=gen.get_state(),
            ),
        )
        if epoch % 10 == 0:
            print(
                f"{folder.relative_to(OUT) if folder.is_relative_to(OUT) else folder.name} epoch={epoch} train={train:.3f} val={row.get('validation_rmse', 0):.3f}",
                flush=True,
            )
        if interrupt_after and len(history) == interrupt_after:
            return None
        if va is not None and waiting >= 12:
            break
    if va is None:
        state = model.state_dict()
        best_epoch = len(history)
        best_steps = steps
    checkpoint(folder / "weights.pt", state)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    r = dict(
        recipe=recipe,
        seed=seed,
        best_epoch=best_epoch,
        epochs_run=len(history),
        optimizer_steps=steps,
        checkpoint_steps=best_steps,
        training_windows=int(tr.sum()),
        training_engines=sorted(np.unique(units[tr]).tolist()),
        validation_engines=[] if va is None else sorted(np.unique(units[va]).tolist()),
        inner_rmse=best if va is not None else None,
        seconds=elapsed + time.monotonic() - start,
        files={n: digest(folder / n) for n in ["weights.pt", "history.csv"]},
    )
    save(done, r)
    resume.unlink(missing_ok=True)
    return r
