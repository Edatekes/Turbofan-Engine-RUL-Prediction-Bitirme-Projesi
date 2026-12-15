"""Data and numeric helpers. FD004 training data only; no network dependency."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
import platform
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data_loader import DEFAULT_DATA_DIR as RAW_DIR

ROOT = Path(__file__).resolve().parents[2]
SENSORS = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21]


def data_path():
    return RAW_DIR / "train_FD004.txt"


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure(device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU bulunamadı. Colab çalışma zamanı türünü GPU yapın.")
    return torch.device(device)


def load_data():
    manifest = json.loads((ROOT / "config/fd004.json").read_text())
    source = data_path()
    assert digest(source) == manifest["source_sha256"], "Dataset checksum mismatch"
    assert manifest["features"] == [f"sensor_{s}" for s in SENSORS]
    raw = np.loadtxt(source, dtype=np.float64)
    assert raw.ndim == 2 and raw.shape[1] == 26 and np.isfinite(raw).all()
    ids = np.unique(raw[:, 0]).astype(int)
    assert np.array_equal(ids, np.arange(1, len(ids) + 1))
    assert np.array_equal(np.lexsort((raw[:, 1], raw[:, 0])), np.arange(len(raw)))
    xs = []
    records = []
    for u in ids:
        engine = raw[raw[:, 0] == u]
        assert np.array_equal(engine[:, 1], np.arange(1, len(engine) + 1))
        values = engine[:, np.array(SENSORS) + 4].astype(np.float32)
        assert len(engine) >= 40
        for end in range(40, len(engine) + 1, 5):
            xs.append(values[end - 40 : end])
            records.append((u, end, len(engine) - end, min(125, len(engine) - end)))
    meta = pd.DataFrame(records, columns=["unit_number", "end_cycle", "raw_RUL", "target"])
    outer = []
    for f in manifest["folds"]:
        tr = set(f["training_engines"])
        va = set(f["validation_engines"])
        assert not tr & va and tr | va == set(ids)
        inner = []
        for i in f["inner_folds"]:
            a = set(i["training_engines"])
            b = set(i["validation_engines"])
            assert not a & b and a | b == tr
            inner.extend(b)
        assert sorted(inner) == sorted(tr)
        outer.extend(va)
    assert sorted(outer) == list(ids)
    return raw, np.stack(xs), meta, manifest


def weights(units):
    _, inv, counts = np.unique(units, return_inverse=True, return_counts=True)
    return (len(units) / (len(counts) * counts[inv])).astype(np.float32)


def balanced_loss(pred, target, w):
    # Global training-population weights, NOT re-normalized inside the mini-batch.
    return (w * (pred - target).square()).mean()


def scores(y, p, units):
    e = np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if not np.isfinite(e).all():
        raise ValueError("Nonfinite prediction")
    mse = [np.mean(e[units == u] ** 2) for u in np.unique(units)]
    mae = [np.mean(abs(e[units == u])) for u in np.unique(units)]
    return dict(
        engine_rmse=float(np.sqrt(np.mean(mse))),
        engine_mae=float(np.mean(mae)),
        window_rmse=float(np.sqrt(np.mean(e**2))),
        window_mae=float(np.mean(abs(e))),
    )


@torch.no_grad()
def predict(model, x, device):
    model.eval()
    return np.concatenate(
        [
            model(torch.as_tensor(x[i : i + 256], device=device)).cpu().numpy()
            for i in range(0, len(x), 256)
        ]
    )


def raw_frame(raw):
    cols = (
        ["unit_number", "time_in_cycles"]
        + [f"op_setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.DataFrame(raw, columns=cols)
    df[["unit_number", "time_in_cycles"]] = df[["unit_number", "time_in_cycles"]].astype(int)
    return df


def scale(raw, x, ids):
    from condition_preprocessing import ConditionPreprocessor

    df = raw_frame(raw)
    p = ConditionPreprocessor("condition_zscore").fit(df[df.unit_number.isin(ids)])
    normalized = p.transform(df)
    xx = []
    for _, g in normalized.groupby("unit_number", sort=True):
        values = g[[f"sensor_{s}" for s in SENSORS]].to_numpy(np.float32)
        for end in range(40, len(g) + 1, 5):
            xx.append(values[end - 40 : end])
    result = np.stack(xx)
    assert result.shape == x.shape
    return result, p.state()


def attach_conditions(raw, meta, state):
    from condition_preprocessing import ConditionPreprocessor

    p = ConditionPreprocessor.from_state(state)
    df = raw_frame(raw)
    df["condition"] = p.conditions(df)
    rows = []
    for u, g in df.groupby("unit_number", sort=True):
        c = g.condition.to_numpy()
        for end in range(40, len(g) + 1, 5):
            win = c[end - 40 : end]
            rows.append(
                dict(
                    unit_number=u,
                    end_cycle=end,
                    condition=int(c[end - 1]),
                    last_step_transition=bool(c[end - 1] != c[end - 2]),
                    window_transition_count=int(np.sum(win[1:] != win[:-1])),
                    conditions_in_window=int(len(np.unique(win))),
                )
            )
    cm = pd.DataFrame(rows)
    merged = meta.merge(
        cm, on=["unit_number", "end_cycle"], how="left", validate="one_to_one", sort=False
    )
    assert not merged.condition.isna().any()
    return merged


def rng_state(gen):
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        generator=gen.get_state(),
    )


def restore_rng(r, gen):
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])
    torch.set_rng_state(r["torch"])
    if r["cuda"]:
        torch.cuda.set_rng_state_all(r["cuda"])
    gen.set_state(r["generator"])


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_hash(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def optimizer_to(opt, device):
    for state in opt.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


def environment(device):
    return dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
    )
