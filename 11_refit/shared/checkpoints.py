"""Read-only preflight for a selected outer model. Never use test inputs here."""

import hashlib
import json
from pathlib import Path

import numpy as np
from run_safety import local_path

# The original package used the same training and preprocessing implementations.
ORIGINAL_PACKAGE = "dc6bd6dd9bf97d3c762f03132bf1aa3f6b56d924a08c561bab99399c15928ab7"
# Removing experiments from the catalog did not change any retained fit.
PREVIOUS_PACKAGE = "8ca37236f683f04c903b71f85ff8a5bf679d4498e456f8ea7b551fe3fd73ddd4"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def validate_scaler(state, engines, shape):
    require(
        sorted(state["fitted_engines"]) == sorted(engines),
        "Ölçekleyici motorları uyuşmuyor",
    )
    fields = {"mean": shape, "scale": shape}
    if shape == (6, 21):
        require(state["method"] == "condition_zscore", "Koşul ölçeklemesi eksik")
        fields.update(
            settings_mean=(3,), settings_scale=(3,), centers_standardized=(6, 3)
        )
    for name, size in fields.items():
        v = np.asarray(state[name], dtype=float)
        require(
            v.shape == size and np.isfinite(v).all(),
            f"Ölçekleyici alanı geçersiz: {name}",
        )
        if name.endswith("scale"):
            require((v > 0).all(), f"Geçersiz ölçek: {name}")


def check_model(folder, identity, config, engines):
    key, ds, row = identity["family"], identity["dataset"], identity["selection"]
    classic = key in ("svr", "gb")
    done = read(local_path(folder, folder / "complete.json"))
    require(
        done["identity"] in (
            identity,
            dict(identity, package=PREVIOUS_PACKAGE),
            dict(identity, package=ORIGINAL_PACKAGE),
        ),
        "Paket, model, fold, seed veya seçim uyuşmuyor",
    )
    files = done["files"]
    required = (
        {"model.joblib"}
        if classic
        else {"result.json", "weights.pt", "scaler.json", "history.csv"}
    )
    if not classic and key != "gru":
        required.update(
            ["target_scaler.json", "loss_weights.json", "checkpoint_metrics.json"]
        )
    if ds != "fd001":
        required.add("scaler.json")
    require(
        required <= files.keys(),
        f"Eksik dosya kaydı: {sorted(required - files.keys())}",
    )
    for name, expected in files.items():
        require(Path(name).name == name, "Geçersiz dosya adı")
        path = local_path(folder, folder / name)
        with path.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                f"SHA-256 uyuşmuyor: {name}",
            )
    if "scaler.json" in required:
        validate_scaler(
            read(folder / "scaler.json"), engines, (14,) if ds == "fd001" else (6, 21)
        )
    if ds != "fd001":
        if key == "gru":
            from gru_preprocessing import ConditionPreprocessor
        else:
            from condition_preprocessing import ConditionPreprocessor
        ConditionPreprocessor.from_state(read(folder / "scaler.json"))
    if classic:
        from joblib import load
        from sklearn.svm import SVR
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline

        model = load(folder / "model.joblib")
        estimator = model
        if key == "svr" and ds == "fd001":
            require(
                isinstance(model, Pipeline)
                and isinstance(model.named_steps["standardscaler"], StandardScaler),
                "SVR ölçekleyicisi eksik",
            )
            estimator = model.named_steps["svr"]
        require(
            isinstance(estimator, SVR if key == "svr" else GradientBoostingRegressor),
            "Yanlış model türü",
        )
        params = estimator.get_params()
        require(
            all(
                params[k] == v
                for k, v in {**config["fixed"], **row["parameters"]}.items()
            ),
            "Model parametreleri uyuşmuyor",
        )
        width = 560 if ds == "fd001" else 680
        require(
            np.isfinite(model.predict(np.zeros((1, width)))).all(),
            "Geçersiz model çıktısı",
        )
        return

    import torch

    result = read(folder / "result.json")
    budget = 1 if identity["smoke"] else row["refit_epochs"]
    require(
        result["epochs_run"] == result["best_epoch"] == budget, "Epoch sayısı uyuşmuyor"
    )
    if key == "gru":
        from model import GRURegressor

        require(
            result["seed"] == row["seed"]
            and result["recipe"] == row["recipe"]
            and sorted(result["training_engines"]) == sorted(engines),
            "GRU eğitim kaydı uyuşmuyor",
        )
        model = GRURegressor(len(config["features"]), row["recipe"])
    else:
        import attention

        validate_scaler(read(folder / "target_scaler.json"), engines, ())
        candidate = attention.candidate(row)
        require(
            result["identity"]
            == dict(
                candidate=candidate,
                seed=row["seed"],
                training_engines=sorted(engines),
                validation_engines=[],
                budget=budget,
            ),
            "Eğitim kimliği uyuşmuyor",
        )
        arch = identity["architecture"]
        model = attention.network(key, ds, arch).Model(
            candidate if key == "hybrid" else arch
        )
    weights = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    require(all(torch.isfinite(x).all() for x in weights.values()), "Geçersiz ağırlık")


def validate(folder, identity, config, engines):
    try:
        check_model(folder, identity, config, engines)
    except Exception as exc:
        raise ValueError(f"Model doğrulanamadı: {folder} ({exc})") from exc
