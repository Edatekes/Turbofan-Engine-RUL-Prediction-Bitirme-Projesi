"""Compare local CNN or LSTM runs without reading or replacing published reports."""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notebook_io import publish_notebook, add_rebuild_option

DATASETS = ("fd001", "fd002", "fd004")
GRID = set(product((101, 211, 307, 1001, 2030), range(1, 6)))
SCOPES = ("official_last", "stride5")


def read(path):
    return json.loads(path.read_bytes())


def check(valid, path):
    if not valid:
        raise ValueError(f"Eksik veya tutarsız yerel kayıt: {path}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_checkpoint(folder, arch, record):
    parts = record["checkpoint"].replace("\\", "/").split("/")
    seed, fold = record["seed"], record["fold"]
    check(len(parts) == 4 and parts[:2] == [f"seed_{seed}", f"fold_{fold}"]
          and parts[2].startswith(arch + "__") and parts[3] == "refit", arch)
    if folder is not None:
        for filename, key in (("weights.pt", "sha256"), ("scaler.json", "scaler_sha256"),
                              ("target_scaler.json", "target_scaler_sha256")):
            path = folder.joinpath(*parts, filename)
            check(digest(path) == record[key], path)


def verify_metrics(folder, predictions, conditional=False):
    prefix = "condition_" if conditional else ""
    path = folder / (prefix + "model_scores.csv")
    scores = pd.read_csv(path)
    groups = ["scope", "seed"] + (["condition"] if conditional else [])
    keys = groups + ["fold"]
    check(not scores.duplicated(keys).any(), path)
    check(set(scores.scope) == set(SCOPES), path)
    for scope, mask in zip(SCOPES, (predictions.is_final, predictions.is_stride5)):
        selected = predictions[mask]
        group = keys[1:]
        counts = selected.groupby(group).size()
        stored = scores[scores.scope == scope].set_index(group).sort_index()
        check(counts.index.equals(stored.index), path)
        if not conditional:
            check(set(counts.index) == GRID, path)
        delta = selected.prediction - selected.target
        errors = selected.assign(sq=delta**2, absolute=delta.abs())
        per_engine = errors.groupby(group + ["unit_number"])[["sq", "absolute"]].mean()
        means = per_engine.groupby(level=group).mean()
        np.testing.assert_array_equal(counts, stored.windows)
        np.testing.assert_array_equal(per_engine.groupby(level=group).size(), stored.motors)
        np.testing.assert_allclose(np.sqrt(means.sq), stored.engine_rmse, atol=1e-5, rtol=0)
        np.testing.assert_allclose(means.absolute, stored.engine_mae, atol=1e-5, rtol=0)
    cols = ["engine_rmse", "engine_mae", "window_rmse", "window_mae"]
    seeds = scores.groupby(groups)[cols].mean().reset_index()
    pd.testing.assert_frame_equal(seeds, pd.read_csv(folder / (prefix + "seed_scores.csv")),
                                  check_exact=False, rtol=0, atol=1e-10)
    stats = dict(rmse_mean=("engine_rmse", "mean"), rmse_std=("engine_rmse", "std"),
                 mae_mean=("engine_mae", "mean"))
    if not conditional:
        stats["mae_std"] = ("engine_mae", "std")
    summary = seeds.groupby([k for k in groups if k != "seed"]).agg(**stats).reset_index()
    saved = pd.read_csv(folder / (prefix + "summary.csv"))
    pd.testing.assert_frame_equal(summary, saved, check_exact=False, rtol=0, atol=1e-10)
    return saved


def resolve_training_dir(runs, ds, arch, experiment):
    candidates = [runs / ds / experiment]
    if arch.startswith("lstm_"):
        candidates.append(runs / ds / "lstm_attention_163216" / arch)
    elif ds in ("fd002", "fd004") and experiment == "cnn_attention_4model":
        candidates.append(runs / f"{ds}_cnn4")
    found = [p for p in candidates if p.is_dir()]
    if len(found) != 1:
        raise ValueError(f"Tek bir eğitim klasörü bekleniyor: {candidates}")
    train = found[0]
    check(train.resolve() == train, train)
    return train


def training_summary(runs, ds, arch, experiment, verification, provenance):
    train = resolve_training_dir(runs, ds, arch, experiment)
    check(read(train / "verification.json")["passed"], train)
    if "training_protocol_sha256" in verification:
        check(digest(train / "protocol.json") == verification["training_protocol_sha256"], train)
    for record in provenance:
        check_checkpoint(train, arch, record)
    rows = [r for r in read(train / "summary.json") if r["architecture"] == arch]
    check(len(rows) == 1, train)
    return rows[0]


def compare(runs, ds, arch, experiment, project):
    folder = runs / "test" / ds / arch
    v = read(folder / "verification.json")
    check(v["passed"] and v["models"] == 25 and v["dataset"] == ds
          and v["new_training_runs"] == 0 and v["unchanged_checkpoints"]
          and not v["test_used_for_selection"], folder)
    if arch.startswith("cnn_"):
        check(v["architecture"] == arch and v["training_experiment"] == experiment, folder)
    records = read(folder / "checkpoint_provenance.json")
    check(len(records) == 25 and {(r["seed"], r["fold"]) for r in records} == GRID, folder)
    for record in records:
        check_checkpoint(None, arch, record)
    pred = pd.read_csv(folder / "predictions.csv")
    check(not pred.duplicated(["seed", "fold", "unit_number", "end_cycle"]).any(), folder)
    check(set(zip(pred.seed, pred.fold)) == GRID, folder)
    check(np.isfinite(pred[["prediction", "target"]]).all().all(), folder)
    check(pred.groupby(["seed", "fold", "unit_number"]).is_final.sum().eq(1).all(), folder)
    check(pred.groupby(["seed", "fold"]).is_final.sum().eq(v["test_motors"]).all(), folder)
    table = verify_metrics(folder, pred).assign(architecture=arch)
    conditions = None
    if ds != "fd001":
        conditions = verify_metrics(folder, pred, conditional=True).assign(architecture=arch)
    if project:
        cv = training_summary(runs, ds, arch, experiment, v, records)
        table["cv_rmse"] = cv["rmse_mean"]
        table["cv_mae"] = cv["mae_mean"]
    return table, conditions, v


def metric(row, key):
    return f"{row[key + '_mean']:.3f} ± {row[key + '_std']:.3f}"


def dataset_report(out, family, ds, data, rebuild):
    out.mkdir(exist_ok=True)
    table = pd.concat([t for t, _, _ in data], ignore_index=True)
    table.to_csv(out / "official_test_comparison.csv", index=False)
    lines = [f"# {family} · {ds.upper()} · Yerel resmî test sonuçları", "",
             "Her tohum için beş dış modelin puanları ortalanır. Tabloda beş tohumun "
             "ortalaması ve örnek standart sapması çevrim cinsinden gösterilir.", "",
             "Son gözlem her motoru kapsar. Stride5, 40. çevrimden itibaren beş çevrim "
             "aralıklı pencereleri kapsar. RUL üst sınırı 125 çevrimdir.", "",
             "| Model | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |",
             "|---|---:|---:|---:|---:|"]
    for arch, group in table.groupby("architecture", sort=False):
        rows = group.set_index("scope")
        values = [metric(rows.loc[s], k) for s in SCOPES for k in ("rmse", "mae")]
        lines.append("| " + " | ".join([arch, *values]) + " |")
    last = table[table.scope == "official_last"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(last.architecture, last.rmse_mean, yerr=last.rmse_std, capsize=4)
    ax.tick_params(axis="x", labelsize=8)
    ax.set(ylabel="Son gözlem RMSE (çevrim)", title=ds.upper())
    fig.tight_layout()
    fig.savefig(out / "official_test_comparison.png", dpi=140)
    plt.close(fig)
    lines.extend(["", "![Son gözlem](official_test_comparison.png)"])
    if ds != "fd001":
        conditions = pd.concat([c for _, c, _ in data], ignore_index=True)
        conditions.to_csv(out / "official_test_condition_comparison.csv", index=False)
        lines.extend(["", "## Son gözlemde çalışma koşuluna göre hatalar", "",
                      "| Model | Koşul | RMSE | MAE |", "|---|---|---:|---:|"])
        fig, ax = plt.subplots(figsize=(9, 4))
        for arch, g in conditions[conditions.scope == "official_last"].groupby("architecture"):
            ax.errorbar(g.condition + 1, g.rmse_mean, yerr=g.rmse_std, marker="o", label=arch)
            for r in g.itertuples():
                lines.append(f"| {arch} | C{r.condition+1} | {r.rmse_mean:.3f} ± {r.rmse_std:.3f} | {r.mae_mean:.3f} |")
        ax.set(xlabel="Çalışma koşulu", ylabel="Son gözlem RMSE (çevrim)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "official_test_condition_errors.png", dpi=140)
        plt.close(fig)
        lines.extend(["", "![Koşul hataları](official_test_condition_errors.png)"])
    (out / "OFFICIAL_TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [lines[0]]},
             {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
              "source": ["import pandas as pd\nfrom IPython.display import display, Image\n",
                         "display(pd.read_csv('official_test_comparison.csv'))\n",
                         "display(Image(filename='official_test_comparison.png'))"]}]
    publish_notebook(out / "OFFICIAL_TEST_RESULTS.ipynb",
                     dict(cells=cells, metadata={"kernelspec": {"name":"python3", "display_name":"Python 3"}},
                          nbformat=4, nbformat_minor=4), rebuild=rebuild)
    audit = dict(passed=True, dataset=ds, models=100, persisted_prediction_metrics_recomputed=True,
                 condition_metrics_recomputed=ds != "fd001", seed_aggregates_verified=True,
                 metric_tolerance_cycles=1e-5, experiments_detail=[v for _, _, v in data])
    (out / "official_test_report_verification.json").write_text(json.dumps(audit, indent=2))
    return table.assign(dataset=ds)


def project_report(out, family, tables):
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(out / "comparison.csv", index=False)
    lines = [f"# {family} · Yerel eğitim ve resmî test karşılaştırması", "",
             "Dış doğrulama ve resmî test farklı motorlar üzerinde ölçülür. "
             "Hatalar çevrim cinsinden verilir."]
    for ds, table in combined.groupby("dataset"):
        lines.extend(["", f"## {ds.upper()}", "",
                      "| Model | Dış RMSE | Dış MAE | Son gözlem RMSE | Son gözlem MAE | Stride5 RMSE | Stride5 MAE |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for arch, group in table.groupby("architecture", sort=False):
            rows = group.set_index("scope")
            last = rows.loc["official_last"]
            values = [metric(rows.loc[s], k) for s in SCOPES for k in ("rmse", "mae")]
            lines.append("| " + " | ".join([arch, f"{last.cv_rmse:.3f}", f"{last.cv_mae:.3f}", *values]) + " |")
        lines.extend(["", f"[Ayrıntılı {ds.upper()} raporu]({ds}/OFFICIAL_TEST_REPORT.md)"])
    (out / "YEREL_KARSILASTIRMA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "verification.json").write_text(json.dumps(dict(
        passed=True, experiments=12, checkpoints=300, new_training_runs=0), indent=2))


def main(root, family, architectures, experiment_name, *, project):
    parser = argparse.ArgumentParser()
    if not project:
        parser.add_argument("--dataset", required=True, choices=DATASETS)
    add_rebuild_option(parser)
    args = parser.parse_args()
    datasets = DATASETS if project else (args.dataset,)
    runs = root / "runs"
    reports = runs / "local_reports"
    if runs.resolve() != runs or reports.resolve() != reports:
        parser.error("Yerel rapor dizini bağlantı olamaz.")
    for ds in datasets:
        for arch in architectures:
            folder = runs / "test" / ds / arch
            if folder.resolve() != folder or not (folder / "verification.json").is_file():
                parser.error(f"{ds}/{arch} için yerel test çıktısı eksik veya geçersiz: {folder}")
    reports.mkdir(parents=True, exist_ok=True)
    scope = "all" if project else args.dataset
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    with tempfile.TemporaryDirectory(dir=reports) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        tables = []
        for ds in datasets:
            data = []
            for arch in architectures:
                try:
                    data.append(compare(runs, ds, arch, experiment_name(ds, arch), project))
                except (OSError, ValueError, AssertionError, KeyError) as error:
                    parser.error(f"{ds}/{arch} doğrulanamadı. Rapor oluşturulmadı. {error}")
            check(all(v["test_files"] == data[0][2]["test_files"] for _, _, v in data), ds)
            tables.append(dataset_report(stage / ds if project else stage, family, ds, data,
                                         args.rebuild_notebook))
        if project:
            project_report(stage, family, tables)
        dest = reports / f"{family.lower()}_{scope}_{stamp}_{uuid4().hex[:10]}"
        stage.rename(dest)
    print(dest / ("YEREL_KARSILASTIRMA.md" if project else "OFFICIAL_TEST_REPORT.md"))
