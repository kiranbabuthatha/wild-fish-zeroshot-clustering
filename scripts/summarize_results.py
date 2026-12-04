"""Aggregate Lean Plan RQ1 and RQ2 experiment outputs into CSV tables and Markdown."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

EXPERIMENT_CATALOG: dict[str, dict[str, str]] = {
    "fishwio_dinov3_demo": {"run_id": "R01", "group": "rq1_core", "dataset": "FishWIO", "condition": "Native box CLS"},
    "frgt_smoke_test": {"run_id": "R02", "group": "rq1_core", "dataset": "FRGT", "condition": "Native box CLS"},
    "r03_fjordfish_dinov3_vitb16": {"run_id": "R03", "group": "rq1_core", "dataset": "FjordFish Wild", "condition": "Native box CLS"},
    "r04_fishwio_dinov3_vith16plus": {"run_id": "R04", "group": "rq1_core", "dataset": "FishWIO", "condition": "Native box CLS"},
    "r05_frgt_dinov3_vith16plus": {"run_id": "R05", "group": "rq1_core", "dataset": "FRGT", "condition": "Native box CLS"},
    "r06_fjordfish_dinov3_vith16plus": {"run_id": "R06", "group": "rq1_core", "dataset": "FjordFish Wild", "condition": "Native box CLS"},
    "r07_fishwio_bioclip25": {"run_id": "R07", "group": "rq1_core", "dataset": "FishWIO", "condition": "Native box CLS"},
    "r08_frgt_bioclip25": {"run_id": "R08", "group": "rq1_core", "dataset": "FRGT", "condition": "Native box CLS"},
    "r09_fjordfish_bioclip25": {"run_id": "R09", "group": "rq1_core", "dataset": "FjordFish Wild", "condition": "Native box CLS"},
    "r10_frgt_masked_dinov3_vitb16": {"run_id": "R10", "group": "ablation", "dataset": "FRGT", "condition": "Foreground mask ON"},
    "r10b_frgt_masked_dinov3_vith16plus": {"run_id": "R10b", "group": "ablation", "dataset": "FRGT", "condition": "Foreground mask ON"},
    "r11_fishwio_patchmean_dinov3_vitb16": {"run_id": "R11", "group": "ablation", "dataset": "FishWIO", "condition": "patch_mean pooling"},
    "r11b_fishwio_patchmean_dinov3_vith16plus": {"run_id": "R11b", "group": "ablation", "dataset": "FishWIO", "condition": "patch_mean pooling"},
    "r12_rq2_shared_native_vith16plus": {"run_id": "R12", "group": "rq2", "dataset": "OzFish+FishWIO (20 shared)", "condition": "Native resolution"},
    "r13_rq2_shared_64px_vith16plus": {"run_id": "R13", "group": "rq2", "dataset": "OzFish+FishWIO (20 shared)", "condition": "64px fair control"},
    "r12b_rq2_shared_native_bioclip25": {"run_id": "R12b", "group": "rq2", "dataset": "OzFish+FishWIO (20 shared)", "condition": "Native resolution"},
    "r13b_rq2_shared_64px_bioclip25": {"run_id": "R13b", "group": "rq2", "dataset": "OzFish+FishWIO (20 shared)", "condition": "64px fair control"},
    "r14_rq2_hodor_proxy_dinov3_vith16plus": {"run_id": "R14", "group": "rq2_proxy", "dataset": "FjordFish Wild + HODOR (query)", "condition": "Baltic OOD dry run"},
    "r15_rq2_hodor_proxy_bioclip25": {"run_id": "R15", "group": "rq2_proxy", "dataset": "FjordFish Wild + HODOR (query)", "condition": "Baltic OOD dry run"},
}


def _best_row(df: pd.DataFrame, *, space: str | None = None, methods: list[str] | None = None) -> pd.Series | None:
    sub = df
    if space is not None:
        sub = sub[sub["space"] == space]
    if methods is not None:
        sub = sub[sub["method"].isin(methods)]
    if sub.empty:
        return None
    return sub.sort_values("v_measure", ascending=False).iloc[0]


def _extract_run_row(exp_dir: Path) -> dict[str, Any] | None:
    summary_path = exp_dir / "summary.json"
    clust_path = exp_dir / "clustering_metrics.csv"
    if not summary_path.is_file() or not clust_path.is_file():
        return None

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    clust = pd.read_csv(clust_path)
    name = summary["experiment"]
    meta = EXPERIMENT_CATALOG.get(
        name,
        {"run_id": name, "group": "other", "dataset": name, "condition": summary.get("pooling", "")},
    )

    ward_hd = _best_row(clust, space="high_dim", methods=["ward"])
    best_fixed_hd = _best_row(clust, space="high_dim", methods=["ward", "kmeans", "gmm"])
    hdb_umap = _best_row(clust, space="umap", methods=["hdbscan"])
    hdb_hd = _best_row(clust, space="high_dim", methods=["hdbscan"])
    hdb_best = _best_row(clust, methods=["hdbscan"])

    rq2 = summary.get("rq2") or {}
    cross = rq2.get("cross_dataset_species_match") or {}
    top_species = rq2.get("query_top1_nearest_reference_species") or {}
    top3_str = ", ".join(f"{k} ({v})" for k, v in list(top_species.items())[:3]) if top_species else ""

    return {
        "run_id": meta["run_id"],
        "experiment": name,
        "group": meta["group"],
        "dataset": meta["dataset"],
        "condition": meta["condition"],
        "backbone": summary.get("backbone"),
        "pooling": summary.get("pooling"),
        "n_samples": int(summary.get("num_samples", 0)),
        "embedding_dim": int(summary.get("embedding_dim", 0)),
        "ward_hd_v": float(ward_hd["v_measure"]) if ward_hd is not None else None,
        "ward_hd_ari": float(ward_hd["ari"]) if ward_hd is not None else None,
        "best_fixed_hd_method": str(best_fixed_hd["method"]) if best_fixed_hd is not None else None,
        "best_fixed_hd_v": float(best_fixed_hd["v_measure"]) if best_fixed_hd is not None else None,
        "best_fixed_hd_ari": float(best_fixed_hd["ari"]) if best_fixed_hd is not None else None,
        "best_fixed_hd_sil": float(best_fixed_hd["silhouette"]) if best_fixed_hd is not None else None,
        "hdb_umap_v": float(hdb_umap["v_measure"]) if hdb_umap is not None else None,
        "hdb_umap_ari": float(hdb_umap["ari"]) if hdb_umap is not None else None,
        "hdb_umap_sil": float(hdb_umap["silhouette"]) if hdb_umap is not None else None,
        "hdb_umap_dbcv": float(hdb_umap["dbcv"]) if hdb_umap is not None and pd.notna(hdb_umap["dbcv"]) else None,
        "hdb_umap_clusters": int(hdb_umap["n_clusters"]) if hdb_umap is not None else None,
        "hdb_umap_noise": float(hdb_umap["noise_fraction"]) if hdb_umap is not None else None,
        "hdb_hd_noise": float(hdb_hd["noise_fraction"]) if hdb_hd is not None else None,
        "hdb_best_space": str(hdb_best["space"]) if hdb_best is not None else None,
        "hdb_best_v": float(hdb_best["v_measure"]) if hdb_best is not None else None,
        "rq2_entropy": rq2.get("mean_normalized_dataset_entropy"),
        "rq2_same_ds_rate": rq2.get("mean_same_dataset_neighbor_rate"),
        "rq2_shared_species": cross.get("n_shared_species"),
        "rq2_top1_cross_acc": cross.get("top1_cross_dataset_accuracy"),
        "rq2_knn_cross_prec": cross.get("knn_cross_dataset_precision"),
        "rq2_self_knn_ood": rq2.get("mean_self_knn_ood"),
        "rq2_n_query": rq2.get("n_query_samples"),
        "rq2_query_ood_mean": rq2.get("mean_query_vs_open_ood"),
        "rq2_query_ood_p90": rq2.get("p90_query_vs_open_ood"),
        "rq2_ref_ood_mean": rq2.get("mean_ref_self_knn_ood"),
        "rq2_query_top3_ref": top3_str,
    }


def _collect_projections(metrics_root: Path) -> pd.DataFrame:
    frames = []
    for exp_dir in sorted(metrics_root.iterdir()):
        proj_path = exp_dir / "projection_metrics.csv"
        summary_path = exp_dir / "summary.json"
        if not exp_dir.is_dir() or not proj_path.is_file() or not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        df = pd.read_csv(proj_path)
        meta = EXPERIMENT_CATALOG.get(
            summary["experiment"],
            {"run_id": summary["experiment"], "dataset": summary["experiment"], "condition": summary.get("pooling", "")},
        )
        df.insert(0, "run_id", meta["run_id"])
        df.insert(1, "experiment", summary["experiment"])
        df.insert(2, "dataset", meta["dataset"])
        df.insert(3, "backbone", summary["backbone"])
        df.insert(4, "condition", meta["condition"])
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _df_to_markdown(df: pd.DataFrame, cols: list[str], float_cols: set[str] | None = None) -> str:
    if df.empty:
        return "_No completed runs in this category yet._\n"
    fcols = float_cols or set()
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(_fmt(v, 4 if c in fcols else 3) if isinstance(v, float) else _fmt(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize completed RQ1 and RQ2 experiment outputs")
    parser.add_argument("--metrics-dir", type=Path, default=Path("outputs/metrics"))
    parser.add_argument("--tables-dir", type=Path, default=Path("outputs/metrics/summary_tables"))
    parser.add_argument("--report-path", type=Path, default=Path("docs/rq1_rq2_results.md"))
    args = parser.parse_args()

    rows = []
    for exp_dir in sorted(args.metrics_dir.iterdir()):
        if exp_dir.is_dir() and exp_dir.name != "summary_tables":
            row = _extract_run_row(exp_dir)
            if row is not None:
                rows.append(row)

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        raise SystemExit("No completed experiment directories found.")

    args.tables_dir.mkdir(parents=True, exist_ok=True)
    rq1_df = all_df[all_df["group"] == "rq1_core"].copy()
    abl_df = all_df[all_df["experiment"].isin([
        "frgt_smoke_test",
        "r10_frgt_masked_dinov3_vitb16",
        "r05_frgt_dinov3_vith16plus",
        "r10b_frgt_masked_dinov3_vith16plus",
        "fishwio_dinov3_demo",
        "r11_fishwio_patchmean_dinov3_vitb16",
        "r04_fishwio_dinov3_vith16plus",
        "r11b_fishwio_patchmean_dinov3_vith16plus",
    ])].copy()
    proj_df = _collect_projections(args.metrics_dir)
    rq2_df = all_df[all_df["group"].isin(["rq2", "rq2_proxy"])].copy()

    rq1_df.to_csv(args.tables_dir / "rq1_backbone_comparison.csv", index=False)
    abl_df.to_csv(args.tables_dir / "rq1_ablations.csv", index=False)
    proj_df.to_csv(args.tables_dir / "projection_fidelity.csv", index=False)
    rq2_df.to_csv(args.tables_dir / "rq2_domain_shift_and_ood.csv", index=False)

    rq1_cols = [
        "run_id", "dataset", "backbone", "n_samples", "embedding_dim",
        "ward_hd_v", "ward_hd_ari", "best_fixed_hd_method", "best_fixed_hd_v",
        "hdb_umap_v", "hdb_umap_ari", "hdb_umap_clusters", "hdb_umap_noise",
    ]
    abl_cols = [
        "run_id", "dataset", "backbone", "condition", "pooling",
        "ward_hd_v", "ward_hd_ari", "best_fixed_hd_method", "best_fixed_hd_v",
        "hdb_umap_v", "hdb_umap_noise",
    ]
    rq2_cols = [
        "run_id", "dataset", "backbone", "condition", "n_samples",
        "ward_hd_v", "hdb_umap_v", "rq2_entropy", "rq2_same_ds_rate",
        "rq2_top1_cross_acc", "rq2_knn_cross_prec", "rq2_query_ood_mean", "rq2_ref_ood_mean",
    ]
    proj_summary = (
        proj_df.groupby(["run_id", "dataset", "backbone", "condition", "reduction"], as_index=False)[
            ["trustworthiness", "continuity", "mean_neighborhood_jaccard"]
        ].mean()
        if not proj_df.empty
        else pd.DataFrame()
    )

    md = [
        "# Lean Plan RQ1 & RQ2 Empirical Results (`RQ1_RQ2_tests`)\n\n",
        "Auto-generated from verified pipeline artifacts under `outputs/metrics/`.\n\n",
        "## 1. RQ1 Backbone Benchmark Across Three Wild Marine Domains\n\n",
        _df_to_markdown(rq1_df.sort_values(["dataset", "backbone"]), rq1_cols, {"ward_hd_v", "ward_hd_ari", "best_fixed_hd_v", "hdb_umap_v", "hdb_umap_ari"}),
        "\n## 2. Ablations: Foreground Mask (`FRGT`) & Token Pooling (`FishWIO`)\n\n",
        _df_to_markdown(abl_df.sort_values(["dataset", "backbone", "run_id"]), abl_cols, {"ward_hd_v", "ward_hd_ari", "best_fixed_hd_v", "hdb_umap_v"}),
        "\n## 3. RQ2 Domain Shift, Resolution Equalization (`64px`), and `HODOR` Baltic OOD Dry Run\n\n",
        _df_to_markdown(rq2_df.sort_values(["run_id"]), rq2_cols, {"ward_hd_v", "hdb_umap_v", "rq2_entropy", "rq2_same_ds_rate", "rq2_top1_cross_acc", "rq2_knn_cross_prec", "rq2_query_ood_mean", "rq2_ref_ood_mean"}),
        "\n### `HODOR` Query Nearest-Reference Species Summary\n\n",
    ]
    for _, r in rq2_df[rq2_df["group"] == "rq2_proxy"].iterrows():
        md.append(
            f"- **`{r['run_id']}` (`{r['backbone']}`)**: `{int(r['rq2_n_query'])}` cropped `HODOR` boxes vs `690` `FjordFish Wild` boxes -> "
            f"query kNN OOD = `{r['rq2_query_ood_mean']:.4f}` (p90 `{r['rq2_query_ood_p90']:.4f}`) vs reference self-OOD `{r['rq2_ref_ood_mean']:.4f}`; "
            f"shared `Gadus morhua` Top-1 cross-dataset match = `{r['rq2_top1_cross_acc']:.4f}`; "
            f"top-3 nearest reference species: {r['rq2_query_top3_ref']}.\n"
        )

    md.append("\n## 4. Projection Fidelity (`PCA` vs `t-SNE` vs `UMAP`)\n\n")
    if not proj_summary.empty:
        md.append(_df_to_markdown(
            proj_summary.sort_values(["run_id", "reduction"]),
            ["run_id", "dataset", "backbone", "condition", "reduction", "trustworthiness", "continuity", "mean_neighborhood_jaccard"],
            {"trustworthiness", "continuity", "mean_neighborhood_jaccard"},
        ))

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("".join(md), encoding="utf-8")
    print(f"Wrote 4 summary tables to {args.tables_dir} and report to {args.report_path} ({len(all_df)} runs).")


if __name__ == "__main__":
    main()
