"""Resolve locally verified FD001 outer and inner checkpoints for continual learning."""
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
NAME = "cnn_self_attention_last"
PACKAGE = HERE / "experiments/fd001" / NAME
CNN = HERE / "runs/fd001" / NAME
RAW = HERE.parent / "01_veri_yukleme/data/raw/CMAPSSData"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(valid, message):
    if not valid:
        raise ValueError(f"FD001 başlangıç kontrolü başarısız: {message}")


def selections():
    if not (CNN / "verification.json").is_file():
        raise FileNotFoundError(f"Önce FD001 {NAME} eğitimini tamamlayın: {CNN}")
    audit = read(CNN / "verification.json")
    require(audit["passed"] and audit["refits"] == 25 and audit["official_test_used"] is False
            and audit["selection_and_earlystop_verified"] and audit["sensor_and_target_scalers_recomputed"],
            "eğitim doğrulaması")
    cfg = read(PACKAGE / "config/experiment.json")
    protocol = read(CNN / "protocol.json")
    require(protocol["config"] == cfg and cfg["official_test_used"] is False, "deney ayarları")
    manifest = PACKAGE / "package_manifest.json"
    require(protocol["package_sha256"] in {sha(manifest), read(manifest)["pre_report_package_sha256"], read(manifest)["previous_package_sha256"]}, "paket")
    for name, expected in read(manifest)["files"].items():
        if name.startswith(("src/", "config/", "scripts/")):
            require(sha(PACKAGE/name) == expected, name)
    folds = PACKAGE / "config/fd001_folds.json"
    require(protocol["folds_sha256"] == sha(folds), "motor bölmeleri")
    require(protocol["source_sha256"] == read(folds)["source_sha256"] == sha(RAW / "train_FD001.txt"),
            "eğitim dosyası")
    rows = read(CNN / "selected_models.json")
    choices = {(r["fold"], r["seed"]): r for r in rows}
    require(len(rows) == 25 and set(choices) == {(f, s) for f in range(1, 6) for s in cfg["seeds"]},
            "25 farklı dış bölme ve tohum bekleniyor")
    for row in rows:
        candidate = {k: row[k] for k in ("id", "architecture", "lr")}
        require(row["selected"] and row["valid"] and candidate in cfg["candidates"]
                and row["architecture"] == NAME, "aday kimliği")
    return choices


def resolve(choices, fold, seed, inner):
    require(inner in (0, 1, 2, 3) and (fold, seed) in choices, "bölme veya tohum")
    row = choices[fold, seed]
    stage = f"inner_{inner}" if inner else "refit"
    path = CNN / f"seed_{seed}" / f"fold_{fold}" / row["id"] / stage
    result = read(path / "result.json")
    identity = result["identity"]
    require(identity["seed"] == seed and identity["candidate"] ==
            {k: row[k] for k in ("id", "architecture", "lr")}, str(path))
    outer = read(PACKAGE / "config/fd001_folds.json")["folds"][fold - 1]
    split = outer["inner_folds"][inner - 1] if inner else outer
    train = sorted(split["training_engines"])
    valid = sorted(split["validation_engines"]) if inner else []
    require(identity["training_engines"] == train and identity["validation_engines"] == valid
            and set(train).isdisjoint(valid) and set(train + valid) <= set(outer["training_engines"]),
            "motor ayrımı")
    require(result["best_epoch"] == (row["best_epochs"][inner - 1] if inner else median(row["best_epochs"])),
            "epoch seçimi")
    for name in ("weights.pt", "history.csv", "checkpoint_metrics.json", "scaler.json", "target_scaler.json"):
        require(sha(path / name) == result["files"][name], str(path / name))
    for name in ("scaler.json", "target_scaler.json"):
        require(read(path / name)["fitted_engines"] == train, str(path / name))
    return path


def task1_dir(fold, seed, inner):
    return resolve(selections(), fold, seed, inner)


def source_hashes(root):
    """Bind resumed CL chains to the same local source records."""
    choices = selections()
    files = [Path(__file__), CNN / "selected_models.json", CNN / "protocol.json", CNN / "verification.json"]
    for fold, seed in sorted(choices):
        for inner in range(4):
            files.append(resolve(choices, fold, seed, inner) / "result.json")
    return {"../../" + p.relative_to(root.parents[1]).as_posix(): sha(p) for p in files}


if __name__ == "__main__":
    choices = selections()
    for (fold, seed), row in sorted(choices.items()):
        for inner in range(4):
            resolve(choices, fold, seed, inner)
        print(f"fold={fold} seed={seed} {row['id']} OK")
    print("75 iç ve 25 dış başlangıç kaydı doğrulandı.")
