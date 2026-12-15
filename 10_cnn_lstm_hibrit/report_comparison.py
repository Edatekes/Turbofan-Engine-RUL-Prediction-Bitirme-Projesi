"""Summarize completed experiments; never select or train using test scores."""

from pathlib import Path
import argparse
import json
import sys
import numpy as np
import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_io import publish_notebook, add_rebuild_option
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
NAMES = {
    "01_sirali": "Sıralı CNN–LSTM",
    "02_paralel": "Paralel CNN–LSTM",
    "03_paralel_frm": "Paralel + FRM",
    "04_paralel_cbam": "Paralel + CBAM",
}
SEEDS = {101, 211, 307, 1001, 2030}
FOLDS = {(seed, fold) for seed in SEEDS for fold in range(1, 6)}
SCOPES = {"official_last", "stride5"}


def validate_inputs(p, name):
    def read(file):
        return json.loads((p / file).read_bytes())

    v = read("verification.json")
    tv = read("official_test/verification.json")
    if not (
        v["passed"]
        and v["refits"] == 25
        and tv["passed"]
        and tv["new_training_runs"] == 0
        and tv["models_used"] == 25
        and tv["test_used_for_selection"] is False
    ):
        raise ValueError(f"{name}: doğrulama kaydı uygun değil")
    (summary,) = read("summary.json")
    arch = name.split("_", 1)[1]
    selected = pd.DataFrame(read("selected_models.json"))
    diag = pd.read_csv(p / "inner_diagnostics.csv")
    sd = diag[diag.selected]
    if (
        summary["architecture"] != arch
        or not selected.architecture.eq(arch).all()
        or not diag.architecture.eq(arch).all()
        or len(selected) != 25
        or set(zip(selected.seed, selected.fold)) != FOLDS
        or len(diag) != 600
        or len(sd) != 75
        or diag.duplicated(["seed", "fold", "inner", "id"]).any()
        or set(zip(sd.seed, sd.fold, sd.id, sd.inner))
        != {(r.seed, r.fold, r.id, i) for r in selected.itertuples() for i in (1, 2, 3)}
    ):
        raise ValueError(f"{name}: iç seçim ve eğitim kayıtları uyuşmuyor")
    scores = pd.read_csv(p / "official_test/test_seed_scores.csv")
    sm = pd.read_csv(p / "official_test/test_model_scores.csv")
    if (
        len(sm) != 50
        or len(scores) != 10
        or set(zip(sm.scope, sm.seed, sm.fold))
        != {(c, s, f) for c in SCOPES for s, f in FOLDS}
        or set(zip(scores.scope, scores.seed))
        != {(c, s) for c in SCOPES for s in SEEDS}
    ):
        raise ValueError(f"{name}: eksik veya tekrarlı resmî test skoru")
    keys = ["scope", "seed"]
    metrics = ["engine_rmse", "engine_mae"]
    calculated = sm.groupby(keys)[metrics].mean()
    actual = scores.set_index(keys).sort_index()[metrics]
    if not np.isfinite(sm[metrics]).all().all() or not np.allclose(
        calculated, actual, rtol=0, atol=1e-8
    ):
        raise ValueError(f"{name}: model ve tohum skorları uyuşmuyor")
    return summary, selected, diag, sd, scores, sm, v, tv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", choices=["auto", "published", "local"], default="auto"
    )
    add_rebuild_option(parser)
    args = parser.parse_args()
    runs = ROOT / "runs" / "fd001"
    local = args.source == "local" or (
        args.source == "auto" and any((runs / n).exists() for n in NAMES)
    )
    source = "local" if local else "published"
    paths = {n: runs / n if local else ROOT / "fd001" / n / "results" for n in NAMES}
    try:
        data = {n: validate_inputs(p, n) for n, p in paths.items()}
    except FileNotFoundError as exc:
        raise SystemExit(
            f"{source} eksik dosya: {exc.filename}. Dört deney aynı kaynaktan tamamlanmalı. Yayımlanmış sonuçlar için --source published kullanın."
        ) from exc
    out = runs / ("comparison_" + source)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    sources = []
    for name, title in NAMES.items():
        summary, selected, diag, sd, scores, sm, v, tv = data[name]
        p = out / name
        (p / "official_test").mkdir(parents=True, exist_ok=True)
        row = dict(
            model=name,
            title=title,
            outer_rmse=summary["rmse_mean"],
            outer_rmse_std=summary["rmse_std"],
            outer_mae=summary["mae_mean"],
            outer_mae_std=summary["mae_std"],
            inner_train=summary["training_rmse"],
            inner_validation=summary["validation_rmse"],
            gap=summary["gap"],
            best_to_last=summary["degradation"],
            inner_budget_hits=int((diag.last_epoch == 100).sum()),
            selected_budget_hits=int((sd.last_epoch == 100).sum()),
            selected_best_epoch_mean=float(sd.best_epoch.mean()),
        )
        for scope in ["stride5", "official_last"]:
            g = scores[scores.scope == scope]
            row[scope + "_rmse"] = float(g.engine_rmse.mean())
            row[scope + "_rmse_std"] = float(g.engine_rmse.std())
            row[scope + "_mae"] = float(g.engine_mae.mean())
            row[scope + "_mae_std"] = float(g.engine_mae.std())
        records.append(row)
        pd.DataFrame(selected).groupby(
            ["hidden", "lr", "weight_decay"]
        ).size().reset_index(name="selections").to_csv(
            p / "hyperparameter_selection_counts.csv", index=False
        )
        sources.append(
            dict(
                model=name,
                source=source,
                checkpoint_verification=v,
                test_verification=tv,
            )
        )
        # Supplement per-model official test plots. All 25 models shown; no test winner.
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, scope in zip(axs, ["stride5", "official_last"]):
            for seed, g in sm[sm.scope == scope].groupby("seed"):
                ax.plot(g.fold, g.engine_rmse, "o-", label=str(seed))
            ax.set(xlabel="Outer-fold model", ylabel="Test RMSE (cycles)", title=scope)
            ax.legend(fontsize=7)
        fig.suptitle(title + " — existing checkpoints, inference only")
        fig.tight_layout()
        fig.savefig(p / "official_test/test_model_rmse.png", dpi=140)
        plt.close(fig)
    df = pd.DataFrame(records)
    df.to_csv(out / "comparison.csv", index=False)
    (out / "verification_summary.json").write_text(json.dumps(sources, indent=2))
    lines = [
        "# FD001 — Dört CNN–LSTM deneyi",
        "",
        "Dört deney ayrı yürütüldü. Mimari dışında aynı motor ayrımları, aday alanı ve eğitim kuralları kullanıldı. Test skorlarıyla model/ayar seçimi yapılmadı.",
        "## Mimariler",
        "| Deney | Akış |",
        "|---|---|",
        "| Sıralı | Conv16/k5 → ReLU → Conv32/k3 → LSTM → son hidden → Dropout0,3 → Linear1 |",
        "| Paralel | Aynı girdide CNN ve LSTM → bütün zaman çıktılarında kanal concat → adaptive average pooling → Flatten → Dropout0,3 → Linear1 |",
        "| Paralel + FRM | Aynı paralel kollar; concat sonrasında kanal ağırlıklandırma FRM, sonra aynı başlık |",
        "| Paralel + CBAM | CNN kolunun çıkışına kanal32→8→32 ve zaman attention; sonra concat ve aynı başlık |",
        "İkinci convolution sonrasında ReLU yok. CNN zaman boyutu40 korunur. CNNstride1; pencere stride5. LSTM tek katman ve tek yönlü, hidden16/32. BatchNorm veya ek Dense gizli katmanı yok.",
        "## Ortak protokol",
        "FD001;14 sensör; pencere40;cap125;train/validation/outer/teststride5. Sensör ve motor dengeli hedef StandardScaler yalnız ilgili eğitim motorlarına fit. Motor dengeli standardizeMSE; RMSE/MAE ters dönüşümden sonra.",
        "Adagrad LR0,0003/0,001 × wd0,0001/0,00001 × hidden16/32=8aday. Initial accumulator0,1;eps1e-7;lr_decay0;weight decay bütün parametrelere. Clipnorm1. Scheduler yok. Batch256,max100epoch,patience10,min_delta0,03. Beş tohum101,211,307,1001,2030.",
        "Her modelde600iç eğitim+25refit; motorbazlıouter5/inner3. Aday seçimi üç iç en iyi RMSE ortalaması; refit bütçesi seçilen üç en iyi epoch medyanı. Sonrefit ayrıvalidation/earlystop kullanmaz. Resmî testte aynı25model aynen yüklenir; yeni eğitim yok.",
        "## Dış CV ve resmî test sonuçları",
        "| Model | Outer RMSE | Outer MAE | Test stride5 RMSE | Test son pencere RMSE |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r['title']} | {r['outer_rmse']:.3f} ± {r['outer_rmse_std']:.3f} | {r['outer_mae']:.3f} ± {r['outer_mae_std']:.3f} | {r['stride5_rmse']:.3f} ± {r['stride5_rmse_std']:.3f} | {r['official_last_rmse']:.3f} ± {r['official_last_rmse_std']:.3f} |"
        )
    lines += [
        "",
        "Outer RMSE: her seed için farklı dış motorların tahminlerini birleştirip motor dengeli hesap. Test: aynı seed içindeki5modelin ayrı test skorlarının ortalaması, ardından5seed özeti. Test ensemble tahmin skoru değildir. ± seed örnekstandart sapması; bağımsız veri tekrarı veya güven aralığı değil.",
        "Testsonpencere: her100motora bir tahmin. Teststride5:40,45,...;kısa geçmişlerde ilk satırı sola tekrarlama. TestaraRUL=sonRUL+songözlemçevrimi-pencerebitişi,cap125. 125üstü/negatif tahminler kırpılmaz.",
        "## Öğrenme tanıları",
        "| Model | İç train RMSE | İç validation RMSE | Gap | En iyi-son validation artışı | 100 epoch’a ulaşan iç eğitim |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r['title']} | {r['inner_train']:.3f} | {r['inner_validation']:.3f} | {r['gap']:.3f} | {r['best_to_last']:.3f} | {r['inner_budget_hits']}/600 |"
        )
    lines += [
        "",
        "Eğitim ve doğrulama aynı stride5 ile ölçülür. Küçük gap tek başına başarı değildir: yüksek train/validation hatası yetersiz öğrenmeyle de uyumlu olabilir. Bütçeye ulaşmak tek başına daha uzun eğitimin faydalı olacağını kanıtlamaz. Hiçbir ayar gözlenen sonuçlara göre değiştirilmedi.",
        "## Kaynak",
        "Yerel eğitim ve test kayıtları" if local else "Yayımlanmış FD001 sonuçları",
        "Mimari klasörlerinde seçim sayıları ve 25 modelin test grafikleri yer alır.",
    ]
    (out / "REPORT.md").write_text(
        "\n\n".join(lines).replace("|\n\n|", "|\n|") + "\n", encoding="utf-8"
    )
    cells = [
        nbformat.v4.new_markdown_cell("# FD001 CNN–LSTM karşılaştırması"),
        nbformat.v4.new_code_cell("""from pathlib import Path
import pandas as pd
from IPython.display import display, Image
display(pd.read_csv('comparison.csv'))
for f in sorted(Path.cwd().glob('*/official_test/test_model_rmse.png')):
    display(Image(filename=str(f)))"""),
    ]
    publish_notebook(
        out / "COMPARISON.ipynb",
        nbformat.v4.new_notebook(cells=cells),
        rebuild=args.rebuild_notebook,
    )
    print(out)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
