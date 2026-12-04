# Zero-Shot Clustering of Wild Fish Images Using Vision Transformers

**Master's Thesis Codebase (OVGU Magdeburg & SCHUFI, University of Rostock)**  
**Author:** Kiran Babu Thatha (M.Sc. Digital Engineering, OVGU Magdeburg)  
**Supervisors:** Prof. Dr.-Ing. habil. Holger Theisel (OVGU Magdeburg), Dr. Vivian Helen Fischbach & Sai Dheeraj Reddy Tippani (SCHUFI Project, University of Rostock)

## Overview

This repository contains the base pipeline for evaluating frozen Vision Transformers on wild marine and brackish fish imagery without task-specific training or fine-tuning. Building on Markoff, Bengtson & Ørsted (2026) as the reference study, the codebase is structured around two research questions:

- **RQ1 (Transfer to Wild Fish):** How well do frozen Vision Transformer representations (`DINOv3 ViT-B/16`, `1` larger `DINOv3` `ViT-L` or `ViT-H+`, `BioCLIP 2`), dimensionality reduction (`PCA`, `openTSNE`, `UMAP`), and clustering methods (`HDBSCAN` and `Ward` primary, with `k-means` and `GMM` secondary comparators) transfer from terrestrial wildlife benchmarks to curated wild marine and brackish fish subsets (`~500–1,500` crops)?
- **RQ2 (SCHUFI & Cross-Dataset Relation):** When open fish datasets and cropped `SCHUFI` Baltic Sea images share the same embedding space, do shared species mix together cleanly across cameras under fairness controls (`equalize_resolution: 64px` and locked `SCHUFI` detector cropping), or do images separate by dataset/blur/turbidity/novel Baltic species?

Key methodological controls built into the pipeline:
- Video/track near-duplicate sampling caps (`<= 5` crops per `(video_id, species)`) enabled by default and wild-only dataset filtering (e.g., removing mesocosm cod from `FjordFish` and excluding captive/web subsets from `FishDet-M`).
- Targeted FRGT-only foreground mask ablation (`27,370` binary masks applied **only** to `FRGT`; all other datasets use standard bounding-box crops) and the `equalize_resolution: 64px` cross-dataset resolution control in RQ2.
- Dual-space evaluation: clustering in both 2-D projections and L2-normalized high-D embeddings checked with `Trustworthiness`, `Continuity`, and Neighborhood Jaccard (plus auto-logged label-free `DBCV` and `Silhouette`), while `RQ2` nearest-neighbor mixing, frozen `openTSNE` projection, and OOD scoring run directly in the high-dimensional embedding space.

## Repository Structure

```text
Base_code_Thesis/
├── configs/                  # Experiment YAML configs (default + smoke test + FishWIO demo)
├── docs/                     # Guides for metrics/methods (with visuals) and data sources
├── data/
│   ├── raw/                  # Local raw datasets (not tracked by Git)
│   ├── manifests/            # Standardized dataset CSV manifests (local)
│   └── processed/            # Cropped SCHUFI/HODOR frames & masked subsets (local)
├── outputs/
│   ├── embeddings/           # Cached L2-normalized backbone embeddings
│   ├── metrics/              # RQ1, RQ2, and projection quality JSON/CSV tables
│   └── visual_atlas/         # Interactive HTML embedding explorer plots
├── scripts/                  # CLI entry points (manifests, cropping, main pipeline)
├── src/fish_clustering/      # Core Python package
│   ├── config.py             # YAML config loader
│   ├── data/                 # Manifest builders, samplers, and mask/resize transforms
│   ├── models/               # Frozen ViT / VLM feature extractors and pooling
│   ├── clustering/           # PCA, openTSNE (out-of-sample), UMAP, HDBSCAN/Ward/GMM
│   ├── evaluation/           # RQ1 clustering, Trustworthiness/Continuity, DBCV, RQ2 OOD
│   └── visualization/        # Interactive 2-D visual atlas with distortion/OOD flags
└── tests/                    # Unit tests
```

## Setup

Python 3.10 or 3.11 is recommended:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Quickstart

1. Build unified dataset manifests from local `data/raw/` folders:

```bash
python scripts/build_manifests.py --config configs/smoke_test.yaml
```

2. Run the clustering, evaluation, interactive explorer, and static figure pipeline (add `--extractor-backend dummy` for fast offline smoke checks without GPU checkpoints):

```bash
python scripts/run_pipeline.py --config configs/smoke_test.yaml
```

3. View the results locally:
   - **Interactive Web Explorer (Markoff 2026 style with fish thumbnails, `2-D Projection` vs. `High-D Space` clustering dropdown [`HIGH_DIM_WARD`, `HIGH_DIM_HDBSCAN`], live `V-Measure (High-D)` KPIs, high-D neighbors, centroids/hulls, distortion, and OOD overlay):**
     ```bash
     open outputs/visual_atlas/frgt_smoke_test/explorer/index.html
     ```
     Or serve via local HTTP server:
     ```bash
     python -m http.server 8000 --directory outputs/visual_atlas/frgt_smoke_test/explorer
     ```
   - **Static 300-DPI Thesis Figures:** inspect `outputs/visual_atlas/frgt_smoke_test/figures/*.png`
   - **Metric Tables:** inspect `outputs/metrics/frgt_smoke_test/summary.json`, `clustering_metrics.csv`, and `projection_metrics.csv`

4. Run the unit test suite:

```bash
pytest -v
```

## Local Data Layout

Raw fish datasets and cached embeddings are kept local only and ignored by Git. Place open-source datasets under `data/raw/<dataset_name>/` before building manifests:

- `data/raw/frgt/` (`FRGT` crops and binary masks)
- `data/raw/ozfish/` (`OzFish` crops)
- `data/raw/fishwio/` (`FishWIO` crops and video metadata)
- `data/raw/mediterranean/` (Coastal Mediterranean boxes)
- `data/raw/fjordfish/` (`FjordFish`, filtered to wild RUV frames only)
- `data/raw/brackish/` (`Brackish` Limfjorden dataset)
- `data/raw/deepfish/` (`DeepFish` full habitat frames)
- `data/raw/hodor/` (`HODOR` Baltic Sea Kiel Fjord frames/crops)
- `data/raw/schufi/` (`SCHUFI` Baltic Sea target frames)

### Downloading Datasets

Check which datasets are already present locally or fetch public datasets into `data/raw/` using [`scripts/download_datasets.py`](scripts/download_datasets.py):

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py --dataset frgt --dataset fishwio --dataset fjordfish
```

See [`data/raw/README.md`](data/raw/README.md) for source links, manual repositories, and wild-only filtering notes.

## Documentation

- [**Experiment Plan, Metrics & Review Guide**](docs/experiment_plan.md): How many automated tests vs. thesis experiment runs exist (`15`-run Lean Plan), exact files and metrics collected per run, and how `RQ1` and `RQ2` are compared and reviewed.
- [**Metrics and Methods Guide**](docs/metrics_and_methods.md): Backbone extraction, pooling, DR (`PCA`, `openTSNE`, `UMAP`), clustering (`HDBSCAN`, `Ward`, `k-means`, `GMM`), and every evaluation metric (`V-measure`, `ARI`, `AMI`, `DBCV`, `Trustworthiness`, `Continuity`, `RQ2` mixing and OOD) explained with visual examples.
- [**Data Sources Tracker**](docs/data_sources.md): Unified manifest schema, per-dataset local layout, download methods, wild-only filtering rules, and checklist for adding new datasets.
- [**Project Progress Log**](docs/project_log.md): Living milestone log, experiment metrics table, iteration backlog, and open technical/supervisor questions.

## Development Plan

1. **Initial Structure (done):** Clean folder layout, dependency setup, and YAML configs.
2. **Data & Configs (done):** Typed YAML config loader, unified manifest schema, video-cap sampler, background mask toggle, and resolution control.
3. **Feature Extraction & Reduction (done):** Frozen `DINOv3` (`CLS` and `patch_mean` pooling) + `BioCLIP 2` wrapper, embedding cache, and `openTSNE` out-of-sample projection.
4. **Metrics, Visual Atlas & Pipeline (done):** `V-measure`/`ARI`/`AMI`/`DBCV`/`silhouette`, `Trustworthiness`/`Continuity`, high-D `kNN` mixing & OOD scores, interactive HTML atlas (with `2-D` & `High-D` clustering selector and direct `.npz` cache fast-path), runnable `scripts/run_pipeline.py`, and `pytest` unit tests.
5. **Frame Cropping (pending detector confirmation):** Wire `scripts/crop_schufi_frames.py` once `Grounding DINO` vs. `FishDet-M` is chosen on Baltic Sea frames.
