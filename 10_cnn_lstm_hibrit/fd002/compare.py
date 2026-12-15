"""Validate FD002 official-test endpoints and compare motor-balanced scores."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "runs" / "fd002"
DATA = ROOT.parents[1] / "01_veri_yukleme"
RAW = DATA / "data/raw/CMAPSSData"
MODELS = {
    "01_sirali": "Sıralı CNN–LSTM",
    "02_paralel": "Paralel CNN–LSTM",
    "03_paralel_frm": "Paralel + FRM",
    "04_paralel_cbam": "Paralel + CBAM",
}


def read_json(path):
    return json.loads(path.read_text())


def test_endpoints():
    hashes = read_json(DATA / "cmapss/cmapss_checksums.json")
    for kind in ("train", "test", "RUL"):
        path = RAW / f"{kind}_FD002.txt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
    units = np.loadtxt(RAW / "test_FD002.txt", usecols=0, dtype=int)
    labels = np.loadtxt(RAW / "RUL_FD002.txt", dtype=int)
    rows = []
    for unit, length in zip(*np.unique(units, return_counts=True)):
        grid = set(range(40, length + 1, 5)) or {length}
        for end in sorted(grid | {length}):
            truth = labels[unit - 1] + length - end
            rows.append((unit, end, truth, min(125, truth), end == length, end in grid, max(0, 40-end)))
    return pd.DataFrame(rows, columns=["unit_number", "end_cycle", "raw_RUL", "target", "is_final", "is_stride5", "left_padding"])


def summarize(folder, expected):
    out = RUNS / folder
    test = out / "official_test"
    checked = read_json(out / "verification.json")
    assert checked["passed"] and checked["refits"] == 25
    checked = read_json(test / "verification.json")
    assert checked["passed"] and checked["models_used"] == 25
    predictions = pd.read_csv(test / "test_predictions.csv")
    saved = pd.read_csv(test / "test_model_scores.csv").set_index(["seed", "fold", "scope"])
    seed_values = {}
    for (seed, fold), frame in predictions.groupby(["seed", "fold"]):
        pd.testing.assert_frame_equal(frame[expected.columns].reset_index(drop=True), expected, check_dtype=False)
        for scope, flag in [("official_last", "is_final"), ("stride5", "is_stride5")]:
            part = frame.loc[frame[flag]]
            error = part.prediction - part.target
            rmse = np.sqrt(error.pow(2).groupby(part.unit_number).mean().mean())
            mae = error.abs().groupby(part.unit_number).mean().mean()
            np.testing.assert_allclose([rmse, mae], saved.loc[(seed, fold, scope), ["engine_rmse", "engine_mae"]], atol=2e-5, rtol=0)
        seed_values[(seed, fold)] = True
    assert set(seed_values) == {(s, f) for s in (101, 211, 307, 1001, 2030) for f in range(1, 6)}
    test_seeds = saved.groupby(level=["scope", "seed"]).mean()
    outer = pd.read_csv(out / "seed_scores.csv")
    row = {"model": MODELS[folder]}
    for scope, scores in [("outer", outer), ("official_last", test_seeds.loc["official_last"]), ("stride5", test_seeds.loc["stride5"])]:
        for metric in ("rmse", "mae"):
            values = scores[f"engine_{metric}"]
            row[f"{scope}_{metric}"] = values.mean()
            row[f"{scope}_{metric}_std"] = values.std()
    return row


def main():
    for folder in MODELS:
        for name in ("verification.json", "seed_scores.csv", "official_test/verification.json",
                     "official_test/test_predictions.csv", "official_test/test_model_scores.csv"):
            path = RUNS / folder / name
            if not path.is_file():
                raise SystemExit(f"{folder} için eğitim ve resmî testi tamamlayın. Eksik dosya: {path}")
    expected = test_endpoints()
    table = pd.DataFrame([summarize(folder, expected) for folder in MODELS])
    table.to_csv(RUNS / "comparison.csv", index=False)
    lines = ["# FD002 hibrit model karşılaştırması", "",
             "Hatalar çevrim cinsindendir. Resmî son gözlemde 259 motorun her biri için tek tahmin değerlendirilir. Her tohumda beş dış modelin skorları ortalanır. Tabloda beş tohumun ortalaması ve örnek standart sapması gösterilir.", "",
             "| Mimari | Dış RMSE | Dış MAE | Son gözlem RMSE | Son gözlem MAE |",
             "|---|---:|---:|---:|---:|"]
    for folder, row in zip(MODELS, table.to_dict("records")):
        values = [f"{row[k]:.3f} ± {row[k+'_std']:.3f}".replace(".", ",")
                  for k in ("outer_rmse", "outer_mae", "official_last_rmse", "official_last_mae")]
        lines.append("| " + " | ".join([f"[{row['model']}]({folder}/official_test/)", *values]) + " |")
    lines.extend(["", "[Beş çevrim aralıklı değerlendirme dahil tüm skorlar](comparison.csv)."])
    (RUNS / "COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
