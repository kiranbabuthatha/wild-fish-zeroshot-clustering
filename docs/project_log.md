# Project Progress Log and Iteration Tracker

Living log for the Master's thesis codebase (`wild-fish-zeroshot-clustering`, OVGU Magdeburg & SCHUFI, University of Rostock). Update this file after each experiment run, iteration milestone, or supervisor meeting.

---

## 1. Current Status Snapshot

- **Repository:** `kiranbabuthatha/wild-fish-zeroshot-clustering` (`main`)
- **Runtime:** Python `3.11.18` (`.venv`), PyTorch `2.15.0`, `timm 1.0.31`, `transformers 5.24.1`
- **Unit Test Suite:** `22` passing tests (`pytest -v` covering config, data/manifests, sampling, models/cache, DR/clustering, evaluation metrics, High-D Visual Atlas explorer, and end-to-end pipeline)
- **Datasets Ready Locally (`data/raw/`):** `frgt`, `ozfish`, `fishwio`, `mediterranean`, `fjordfish_wild` (`5,520` wild boxes / `430` Flodevigen mesocosm frames excluded), `hodor` (`300` frames across `25` fish-active Baltic sequences), plus optional optical checks (`brackish`, `deepfish`, `fishinturbidwater`)
- **Datasets Pending Acquisition:** `schufi` (partner Baltic frames from University of Rostock)

---

## 2. Completed Milestones

| Commit | Summary | Key Outputs |
| :---: | :--- | :--- |
| `bdee17a` | Initial project structure | Package skeleton, `.gitignore`, `pyproject.toml`, `configs/default.yaml`, `configs/smoke_test.yaml` |
| `8eab32b` | Dataset downloader & setup | `scripts/download_datasets.py`, `data/raw/README.md`, 7 local datasets mirrored |
| `666e141` | Configs, manifests & sampling | `config.py`, `data/manifest.py`, `data/sampling.py`, `data/preprocessing.py`, `scripts/build_manifests.py` |
| `1f8fc58` | Backbones, cache, DR & clustering | `DINOv3`/`BioCLIP 2`/`DINOv2` wrappers, `.npz` cache, `PCA`/`openTSNE`/`UMAP`, `HDBSCAN`/`Ward`/`k-means`/`GMM` |
| `3c55f88` | Metrics & end-to-end runner | `V-Measure`, `ARI`, `AMI`, `Silhouette`, `DBCV`, `Trustworthiness`, `Continuity`, RQ2 mixing/OOD, `scripts/run_pipeline.py` |
| `36d5697` | Interactive Web Explorer | WebGL `explorer/index.html` with `.webp` thumbnails, FRGT masks, Top-5 high-D neighbors, centroids/hulls, cluster modals |
| `cdcd944` | Static thesis figures & docs | `visualization/figures.py` (300-DPI PNG suite: thumbnail maps, dendrogram, k-sweep, projection quality, RQ2 plots) |
| `1d18268` | Dark mode & HF DINOv3 fallback | Explorer Dark/Light toggle (`localStorage`), gated HuggingFace `transformers` DINOv3 extractor, `configs/fishwio_dinov3_demo.yaml`, dotfile fix |
| `3705067` | Metrics & data documentation | `docs/metrics_and_methods.md` (with visual examples) and `docs/data_sources.md` |
| `9e7d897` | Sampling cap & balanced DINOv3 runs | Per-(video, species) capping, `min_images_per_species` and `top_n_species` filters, real DINOv3 ViT-B/16 benchmarks on `FishWIO` and `FRGT` |
| `2026-12-01` | High-D Visual Atlas dropdown & cache fast-path | Added `2-D Projection` vs. `High-D Space` clustering selector (`HIGH_DIM_WARD`, `HIGH_DIM_HDBSCAN`), live `V-Measure (High-D)` KPIs, and direct `.npz` cache loading in `run_pipeline.py` |

---

## 3. Verified Experiment Results Log

| Date | Experiment (`configs/`) | Backbone / Pooling | Sample Scope | Best 2-D HDBSCAN (`V` / `ARI` / `k`) | Best Fixed-`k` 2-D (`Method` / `V` / `ARI`) | High-D Ward (`V` / `ARI`) | Proj. Quality (`t-SNE` T/C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 2026-11-26 | `fishwio_dinov3_demo` | `dinov3_vitb16` (`cls`, `768-D`) | `FishWIO` (`900` crops, `30` species, `20-30`/sp) | UMAP `0.837` / `0.646` (`k=31`) | UMAP Ward `0.870` / `0.747` | `0.809` / `0.600` | `0.967` / `0.950` |
| 2026-11-26 | `smoke_test` | `dinov3_vitb16` (`cls`, `768-D`) | `FRGT` (`456` crops, `23` classes, `<=20`/cls) | UMAP `0.823` / `0.626` (`k=27`) | UMAP GMM `0.839` / `0.671` | `0.795` / `0.573` | `0.976` / `0.969` |

*Add new rows above whenever running a new backbone (`dinov3_vitl16`, `dinov3_vith16plus`, `bioclip2_vitl14`), pooling (`patch_mean`), mask ablation, or multi-dataset RQ2 sweep.*

---

## 4. Iteration Backlog (Focused 15-Run Lean Plan: 2 Done, 13 Remaining)

### A. RQ1 Core & Focused Ablations (`11` Runs: `9` Core + `2` Ablations)
- [ ] Install `open-clip-torch` and `pyarrow` into `.venv` and run `bioclip2_vitl14` (`hf-hub:imageomics/bioclip-2`) on curated `~500–1,500`-crop subsets (`FishWIO`, `FRGT`, and `OzFish` or `FjordFish`).
- [ ] Benchmark `dinov3_vitl16` (`1024-D`) vs. `dinov3_vith16plus` (`1280-D`) on `fishwio_dinov3_demo` (`900` crops) and lock in **1 larger DINOv3** model alongside `dinov3_vitb16` and `bioclip2_vitl14` across the 3 core datasets (`AquaticCLIP` and full `50k+` sweeps dropped from active runs).
- [ ] Run `1` `cls` vs. `patch_mean` pooling comparison to check if averaging spatial patch tokens reduces reef/water background leakage.
- [ ] Evaluate clusters with `V-Measure` and `ARI` (plus auto-logged label-free `DBCV` and `Silhouette` with zero extra sweeps; `Macro-F1` long-tail and separate taxonomy-depth runs dropped).

### B. Methodological Controls (RQ1 & RQ2)
- [ ] Run `1` paired `FRGT`-only foreground-mask ablation (`use_foreground_mask: false` vs. `true`) on identical sampled crops (foreground masking applies **only** to `FRGT` since only `FRGT` provides `27,370` binary masks; all other datasets use bounding-box crops).
- [x] Fetch `fjordfish` (`FjordFish.zip`) and filter out the `430` IMR Flodevigen `2448x2048` mesocosm cod frames (and non-fish decapods) in `build_fjordfish_wild_manifest` (`5,520` wild fish boxes across `2,538` RUV frames; `OBSEA` kept as literature reference only).

### C. RQ2 Cross-Dataset Bridge & Baltic SCHUFI Transfer (`4` Runs)
- [ ] **RQ2 Runs 1–2 (Resolution Bias Control):** Merge shared-species open benchmarks (`ozfish` + `fishwio` + `mediterranean`) at **native resolution** (Run 1) vs. **`equalize_resolution: 64`** (Run 2) to measure `mean_normalized_dataset_entropy` alongside `top1_cross_dataset_accuracy` & `knn_cross_dataset_precision`.
- [x] Fetch compact fish-active `hodor` sequences (`25` Kiel Fjord sequences -> `300` extracted frames across `7` Baltic fish taxa under `data/raw/hodor/`); `schufi` remains pending partner imagery handoff under `data/raw/schufi/`.
- [ ] Inspect ~20–50 Baltic frames in Week 1 of December and lock in **1** detector in `scripts/crop_schufi_frames.py` (`grounding_dino` vs. `fishdet_m`).
- [ ] **RQ2 Runs 3–4 (SCHUFI Projection & OOD):** Project cropped `SCHUFI` frames out-of-sample into frozen `openTSNE` (`transform_new_points`) + High-D k-NN OOD + Visual Atlas using the best `DINOv3` backbone (Run 3) and `BioCLIP 2` (Run 4).

### D. Explorer & Thesis Reporting Polish
- [ ] Multi-backbone comparison summary script under `scripts/` exporting clean LaTeX/CSV tables directly from `outputs/metrics/*/clustering_metrics.csv` and `projection_metrics.csv`.
- [ ] Prepare an anonymized open-dataset build of the interactive explorer (excluding partner-restricted `SCHUFI` images) for GitHub Pages preview if desired.

---

## 5. Open Questions and Decisions

1. **Larger DINOv3 backbone choice (`1` model beside `dinov3_vitb16` & `bioclip2_vitl14`):**
   - Benchmark `dinov3_vitl16` (`1024-D`, `~300M` params) and `dinov3_vith16plus` (`1280-D`, `~840M` params) on the `900`-crop `fishwio_dinov3_demo` subset with frozen `.npz` caching and lock in **1 larger DINOv3** for the remaining curated `~0.5k–1.5k` subset runs (no `50k+` or `DINOv3-7B` sweeps required in the Lean Plan).
2. **Single detector choice for unboxed Baltic frames (`SCHUFI` / `HODOR`):** Confirm preference (`Grounding DINO` zero-shot prompt vs. `FishDet-M` supervised detector) after a ~20–50 frame visual side-by-side check on Baltic imagery.
3. **`SCHUFI` handoff & Visual Atlas validation (`RQ2`):** Confirm December raw frame transfer date and biologist availability to spot-check OOD flags and Original/Neighbors directly inside the Interactive Visual Atlas.
4. **Public Visual Atlas hosting:** Decide whether to publish anonymized open-dataset explorer outputs (`FRGT`, `FishWIO`, `OzFish`) on GitHub Pages while keeping partner `SCHUFI` imagery strictly local.
