# Project Progress Log and Iteration Tracker

Living log for the Master's thesis codebase (`wild-fish-zeroshot-clustering`, OVGU Magdeburg & SCHUFI, University of Rostock). Update this file after each experiment run, iteration milestone, or supervisor meeting.

---

## 1. Current Status Snapshot

- **Repository:** `kiranbabuthatha/wild-fish-zeroshot-clustering` (branch `RQ1_RQ2_tests`, branched from `main` `8ab6be7`)
- **Runtime:** Python `3.11.18` (`.venv`), PyTorch `2.15.0`, `timm 1.0.31`, `transformers 5.24.1`, `open-clip-torch 4.2.2`, `pyarrow 26.0.1`
- **Unit Test Suite:** `24` passing tests (`pytest -v` covering config, data/manifests, balanced shared-species sampling, models/cache including `BioCLIP 2.5 Huge` & `DINOv3 ViT-7B/16`, `PCA`/`openTSNE`/`UMAP` out-of-sample projection, clustering, `query_datasets` OOD, and Visual Atlas export)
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
| `2026-12-04` | Lean RQ1 & RQ2 execution (`RQ1_RQ2_tests`) | Added `bioclip25_vith14` & `dinov3_vit7b16` loaders (`bfloat16` on MPS), `Grounding DINO` cropping (`130` `HODOR` boxes), `query_datasets` out-of-sample `RQ2` OOD, completed `19` runs (`R01–R15` + paired ablations/models), and compiled [`docs/rq1_rq2_results.md`](rq1_rq2_results.md) |

---

## 3. Verified Experiment Results Log

| Date | Experiment (`configs/`) | Backbone / Pooling | Sample Scope | Best 2-D HDBSCAN (`V` / `ARI` / `k`) | Best Fixed-`k` 2-D (`Method` / `V` / `ARI`) | High-D Ward (`V` / `ARI`) | Proj. Quality (`t-SNE` T/C) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| 2026-11-26 | `fishwio_dinov3_demo` | `dinov3_vitb16` (`cls`, `768-D`) | `FishWIO` (`900` crops, `30` species, `20-30`/sp) | UMAP `0.837` / `0.646` (`k=31`) | UMAP Ward `0.870` / `0.747` | `0.809` / `0.600` | `0.967` / `0.950` |
| 2026-11-26 | `smoke_test` | `dinov3_vitb16` (`cls`, `768-D`) | `FRGT` (`456` crops, `23` classes, `<=20`/cls) | UMAP `0.823` / `0.626` (`k=27`) | UMAP GMM `0.839` / `0.671` | `0.795` / `0.573` | `0.976` / `0.969` |
| 2026-12-04 | `r03_fjordfish_dinov3_vitb16` | `dinov3_vitb16` (`cls`, `768-D`) | `FjordFish Wild` (`690` crops, `13` species) | UMAP `0.032` / `0.003` (`k=2`) | — | `0.354` / `0.168` | `0.928` / `0.900` |
| 2026-12-04 | `r04_fishwio_dinov3_vith16plus` | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | `FishWIO` (`900` crops, `30` species) | UMAP `0.718` / `0.320` (`k=16`) | — | `0.737` / `0.465` | `0.978` / `0.969` |
| 2026-12-04 | `r05_frgt_dinov3_vith16plus` | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | `FRGT` (`456` crops, `23` classes) | UMAP `0.748` / `0.444` (`k=30`) | — | `0.760` / `0.533` | `0.974` / `0.951` |
| 2026-12-04 | `r06_fjordfish_dinov3_vith16plus` | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | `FjordFish Wild` (`690` crops, `13` species) | UMAP `0.503` / `0.186` (`k=5`) | — | `0.536` / `0.322` | `0.956` / `0.951` |
| 2026-12-04 | `r07_fishwio_bioclip25` | `bioclip25_vith14` (`cls`, `1024-D`) | `FishWIO` (`900` crops, `30` species) | UMAP `0.740` / `0.419` (`k=32`) | — | `0.730` / `0.417` | `0.982` / `0.960` |
| 2026-12-04 | `r08_frgt_bioclip25` | `bioclip25_vith14` (`cls`, `1024-D`) | `FRGT` (`456` crops, `23` classes) | UMAP `0.847` / `0.660` (`k=29`) | — | `0.854` / `0.667` | `0.986` / `0.976` |
| 2026-12-04 | `r09_fjordfish_bioclip25` | `bioclip25_vith14` (`cls`, `1024-D`) | `FjordFish Wild` (`690` crops, `13` species) | UMAP `0.388` / `0.149` (`k=13`) | — | `0.392` / `0.197` | `0.945` / `0.939` |

*See [`docs/rq1_rq2_results.md`](rq1_rq2_results.md) and `outputs/metrics/summary_tables/` for full ablation (`R10`/`R10b`, `R11`/`R11b`) and `RQ2` (`R12–R15`) tables.*

---

## 4. Iteration Backlog (Lean Plan Executed on `RQ1_RQ2_tests`; Partner `SCHUFI` Pending)

### A. RQ1 Core & Focused Ablations (`13` Runs Complete)
- [x] Install `open-clip-torch` and `pyarrow` into `.venv` and run `bioclip25_vith14` (`hf-hub:imageomics/bioclip-2.5-vith14`) across `FishWIO` (`R07`), `FRGT` (`R08`), and `FjordFish Wild` (`R09`).
- [x] Run `dinov3_vith16plus` (`1280-D`, `bfloat16` on MPS, `44.1s–107.0s`/run) across `FishWIO` (`R04`), `FRGT` (`R05`), and `FjordFish Wild` (`R06`); also logged local Apple M4 Pro (`24 GB` unified RAM) hardware feasibility for `dinov3_vit7b16` (`6` shards / `26.86 GB` FP32 = `~13.43 GB` `bfloat16` weights alone vs. `~13.73 GiB` free+inactive memory before swap, plus HF Xet download throttled to `71–127 kB/s` at `8.44 GB` after `30+ min`, so local `ViT-7B/16` execution was aborted and kept for HPC/GPU nodes).
- [x] Run `cls` vs. `patch_mean` pooling ablations on `FishWIO` (`R11` `ViT-B/16`, `R11b` `ViT-H+/16`).
- [x] Evaluate clusters with `V-Measure`, `ARI`, `AMI`, and label-free `DBCV`/`Silhouette`.

### B. Methodological Controls (RQ1 & RQ2)
- [x] Run paired `FRGT`-only foreground-mask ablations (`R10` `ViT-B/16`, `R10b` `ViT-H+/16`).
- [x] Fetch `fjordfish` (`FjordFish.zip`) and filter out the `430` IMR Flodevigen `2448x2048` mesocosm cod frames (and non-fish decapods) in `build_fjordfish_wild_manifest` (`5,520` wild fish boxes across `2,538` RUV frames; `OBSEA` kept as literature reference only).

### C. RQ2 Cross-Dataset Bridge & Baltic Transfer (`6` Runs Complete; Partner `SCHUFI` Swap-In Ready)
- [x] **RQ2 Runs 1–2 (`R12`/`R12b` vs. `R13`/`R13b`):** Merged `20` shared `OzFish + FishWIO` species (`600` crops) at native vs. `64px` equalized resolution (`dinov3_vith16plus` & `bioclip25_vith14`).
- [x] Fetch compact fish-active `hodor` sequences (`25` Kiel Fjord sequences -> `300` extracted frames across `7` Baltic fish taxa under `data/raw/hodor/`); `schufi` remains pending partner imagery handoff under `data/raw/schufi/`.
- [x] Cropped `130` Baltic fish boxes from `102/300` `hodor` frames using `Grounding DINO` (`IDEA-Research/grounding-dino-tiny`, `conf=0.25`) in `scripts/crop_schufi_frames.py`.
- [x] **RQ2 Baltic Dry Run (`R14`, `R15`):** Projected `99` sampled cropped `HODOR` queries out-of-sample onto frozen `690`-crop `FjordFish Wild` `openTSNE` + High-D k-NN OOD maps (`dinov3_vith16plus` & `bioclip25_vith14`).
- [ ] **Final `SCHUFI` Handoff Swap-In:** Re-run `crop_schufi_frames.py` + `R14`/`R15` when partner frames arrive under `data/raw/schufi/` and perform biologist Visual Atlas audit.

### D. Explorer & Thesis Reporting Polish
- [x] Multi-backbone comparison summary script (`scripts/summarize_results.py`) exporting `4` CSV tables under `outputs/metrics/summary_tables/` and `docs/rq1_rq2_results.md`.
- [ ] Prepare an anonymized open-dataset build of the interactive explorer (excluding partner-restricted `SCHUFI` images) for GitHub Pages preview if desired.

---

## 5. Open Questions and Decisions

1. **Larger DINOv3 backbone choice (`1` model beside `dinov3_vitb16` & `bioclip2_vitl14`):**
   - Benchmark `dinov3_vitl16` (`1024-D`, `~300M` params) and `dinov3_vith16plus` (`1280-D`, `~840M` params) on the `900`-crop `fishwio_dinov3_demo` subset with frozen `.npz` caching and lock in **1 larger DINOv3** for the remaining curated `~0.5k–1.5k` subset runs (no `50k+` or `DINOv3-7B` sweeps required in the Lean Plan).
2. **Single detector choice for unboxed Baltic frames (`SCHUFI` / `HODOR`):** Confirm preference (`Grounding DINO` zero-shot prompt vs. `FishDet-M` supervised detector) after a ~20–50 frame visual side-by-side check on Baltic imagery.
3. **`SCHUFI` handoff & Visual Atlas validation (`RQ2`):** Confirm December raw frame transfer date and biologist availability to spot-check OOD flags and Original/Neighbors directly inside the Interactive Visual Atlas.
4. **Public Visual Atlas hosting:** Decide whether to publish anonymized open-dataset explorer outputs (`FRGT`, `FishWIO`, `OzFish`) on GitHub Pages while keeping partner `SCHUFI` imagery strictly local.
