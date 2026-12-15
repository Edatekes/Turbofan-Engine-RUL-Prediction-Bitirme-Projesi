"""Fixed-budget outer-fold training."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import (
    balanced_loss,
    cpu_state,
    digest,
    optimizer_to,
    predict,
    restore_rng,
    rng_state,
    scores,
    seed_all,
    state_hash,
    weights,
)

ARCHS = ["lstm_self_attention_pooling"]

CONFIG = dict(batch_size=256, max_epochs=100, patience=6, min_delta=0.05)


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def checkpoint(p, obj, backup=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if backup and p.exists():
        os.replace(p, p.with_name(p.name + ".previous"))
    os.replace(tmp, p)


def read_resume(path):
    for p in [path / "resume.pt", path / "resume.pt.previous"]:
        if p.exists():
            try:
                return torch.load(p, map_location="cpu", weights_only=False)
            except Exception as exc:
                print(f"Checkpoint okunamadı: {p.name}: {exc}", flush=True)
    if any(path.glob("resume.pt*")):
        raise RuntimeError("No readable checkpoint; preserve files for inspection.")
    return None


def target_stats(y, units):
    w = weights(units).astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = float(np.average(y, weights=w))
    var = float(np.average((y - mean) ** 2, weights=w))
    return dict(
        mean=mean,
        scale=float(np.sqrt(var)) if var > 0 else 1.0,
        variance=var,
        weighting="equal total mass for each training engine",
        population_variance=True,
    )


class EarlyStop:
    def __init__(self):
        self.best = float("inf")
        self.best_epoch = 0
        self.anchor = float("inf")
        self.waiting = 0

    def observe(self, value, epoch):
        better = value < self.best
        if better:
            self.best = value
            self.best_epoch = epoch
        if self.anchor - value >= CONFIG["min_delta"]:
            self.anchor = value
            self.waiting = 0
        else:
            self.waiting += 1
        return better

    @property
    def stop(self):
        return self.waiting >= CONFIG["patience"]


def fit(
    Model,
    optimizer,
    c,
    seed,
    x,
    meta,
    trids,
    valids,
    path,
    device,
    budget=None,
    interrupt_after=None,
    heartbeat=None,
):
    budget = CONFIG["max_epochs"] if budget is None else budget
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    identity = dict(
        candidate=c,
        seed=seed,
        training_engines=sorted(trids),
        validation_engines=sorted(valids or []),
        budget=budget,
    )
    if (path / "result.json").exists():
        r = json.loads((path / "result.json").read_text())
        assert r["identity"] == identity
        for f, h in r["files"].items():
            assert digest(path / f) == h, f"Corrupt completed record: {path / f}"
        print(f"SKIP tamamlanmış: {path.relative_to(path.parents[3])}", flush=True)
        return r
    units = meta.unit_number.to_numpy()
    y = meta.target.to_numpy(np.float32)
    tr = np.isin(units, trids)
    va = None if valids is None else np.isin(units, valids)
    assert not (va is not None and np.any(tr & va))
    w = weights(units[tr])
    ts = target_stats(y[tr], units[tr])
    ts.update(fitted_engines=sorted(trids), fitted_windows=int(tr.sum()))
    save(path / "target_scaler.json", ts)
    save(
        path / "loss_weights.json",
        dict(
            training_windows=int(tr.sum()),
            engines=len(trids),
            per_engine={
                str(u): dict(count=int(sum(units[tr] == u)), weight=float(w[units[tr] == u][0]))
                for u in trids
            },
        ),
    )
    yy = ((y - ts["mean"]) / ts["scale"]).astype(np.float32)
    seed_all(seed)
    model = Model(c["architecture"]).to(device)
    initial = state_hash(cpu_state(model))
    opt = optimizer(model, c["lr"])
    gen = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.from_numpy(x[tr]), torch.from_numpy(yy[tr]), torch.from_numpy(w)
        ),
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        generator=gen,
        num_workers=0,
    )
    early = EarlyStop()
    history = []
    steps = 0
    elapsed = 0.0
    best_state = None
    r = read_resume(path)
    if r is not None:
        assert r["identity"] == identity and r["target_scaler"] == ts
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["optimizer"])
        optimizer_to(opt, device)
        early.__dict__.update(r["early"])
        history = r["history"]
        steps = r["steps"]
        elapsed = r["seconds"]
        best_state = r["best_state"]
        restore_rng(r["rng"], gen)
        print(
            f"RESUME {c['id']}: {len(history)} epoch tamam; sıradaki {len(history) + 1}", flush=True
        )
    start = time.monotonic()

    def persist():
        checkpoint(
            path / "resume.pt",
            dict(
                identity=identity,
                target_scaler=ts,
                model=cpu_state(model),
                optimizer=opt.state_dict(),
                early=early.__dict__.copy(),
                history=history,
                steps=steps,
                seconds=elapsed + time.monotonic() - start,
                best_state=best_state,
                rng=rng_state(gen),
            ),
            backup=True,
        )

    if r is None:
        persist()
    for epoch in range(len(history) + 1, budget + 1):
        if va is not None and early.stop:
            break
        model.train()
        loss_sum = 0.0
        n = 0
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = balanced_loss(model(xb), yb, wb)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite MSE")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Nonfinite gradient")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            loss_sum += float(loss.detach()) * len(xb)
            n += len(xb)
        train = scores(y[tr], predict(model, x[tr], device) * ts["scale"] + ts["mean"], units[tr])
        row = dict(
            epoch=epoch,
            learning_rate=c["lr"],
            steps=steps,
            optimization_mse=loss_sum / n,
            training_rmse=train["engine_rmse"],
        )
        if va is not None:
            value = scores(
                y[va], predict(model, x[va], device) * ts["scale"] + ts["mean"], units[va]
            )["engine_rmse"]
            if early.observe(value, epoch):
                best_state = cpu_state(model)
            row.update(
                validation_rmse=value,
                gap=value - train["engine_rmse"],
                patience_count=early.waiting,
            )
        history.append(row)
        persist()
        pd.DataFrame(history).to_csv(path / "history.csv", index=False)
        msg = f"{c['id']} seed={seed} epoch={epoch}/{budget} train={row['training_rmse']:.3f}"
        if va is not None:
            msg += f" val={value:.3f} best={early.best:.3f} patience={early.waiting}/6"
        print(msg, flush=True)
        if heartbeat:
            heartbeat(msg)
        if interrupt_after and len(history) == interrupt_after:
            return None
    if va is None:
        best_state = cpu_state(model)
    model.load_state_dict(best_state)
    checkpoint(path / "weights.pt", best_state)
    pd.DataFrame(history).to_csv(path / "history.csv", index=False)
    metrics = {
        "training": scores(
            y[tr], predict(model, x[tr], device) * ts["scale"] + ts["mean"], units[tr]
        )
    }
    if va is not None:
        metrics["validation"] = scores(
            y[va], predict(model, x[va], device) * ts["scale"] + ts["mean"], units[va]
        )
    save(path / "checkpoint_metrics.json", metrics)
    result = dict(
        identity=identity,
        best_epoch=early.best_epoch if va is not None else len(history),
        epochs_run=len(history),
        stopped_early=va is not None and early.stop,
        steps=steps,
        initial_state_sha256=initial,
        inner_rmse=early.best if va is not None else None,
        seconds=elapsed + time.monotonic() - start,
        files={
            f: digest(path / f)
            for f in [
                "weights.pt",
                "history.csv",
                "checkpoint_metrics.json",
                "loss_weights.json",
                "scaler.json",
                "target_scaler.json",
            ]
            if (path / f).exists()
        },
    )
    save(path / "result.json", result)
    for f in ["resume.pt", "resume.pt.previous"]:
        (path / f).unlink(missing_ok=True)
    return result
