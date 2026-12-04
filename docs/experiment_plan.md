# Thesis Experiment Plan, Metrics & Review Guide

This guide gives a complete, plain-English map of **how many tests and experiments** exist in this thesis (`wild-fish-zeroshot-clustering`), **what files and metrics are collected** for every run, and **how those results are compared and reviewed** to answer Research Questions **`RQ1`** and **`RQ2`**.

---

## 1. How Many Tests & Experiments Are There?

There are two completely separate test counts in this project:

1. **Automated Software Verification Tests (`24` `pytest` unit tests):**  
   Offline unit and end-to-end checks in `tests/test_*.py` (`pytest -v`) that verify configuration loading, manifest builders (including wild-only `FjordFish` filtering and `HODOR` sequence-grouped extraction), video/species sampling caps (including balanced shared-species filtering and `per_dataset` query caps), FRGT mask & `64px` resolution preprocessing, backbone caching (`DINOv3 ViT-B/16`, `DINOv3 ViT-H+/16`, `DINOv3 ViT-7B/16`, `BioCLIP 2.5 Huge`), `PCA`/`openTSNE`/`UMAP` out-of-sample projection, clustering algorithms (`HDBSCAN`, `Ward`, `k-means`, `GMM`), metric formulas (`query_datasets` OOD), and Interactive Visual Atlas export (`HIGH_DIM_WARD` / `HIGH_DIM_HDBSCAN`, thumbnails, static figures).  
   - *Purpose:* Software correctness only — **zero thesis claims come from these `24` unit tests**.

2. **Thesis Experiment Runs (`19` Completed Lean Runs on Branch `RQ1_RQ2_tests`):**  
   Rather than running slow `50k+`-image full-corpus sweeps across redundant models, the thesis follows a focused Lean Plan on curated `~450–900`-crop subsets (balanced by `min_images_per_species`, `top_n_species`, and capped at **`<= 5` crops per `(video_id, species)`** so burst video frames never inflate clustering scores) — full compiled tables live in [`docs/rq1_rq2_results.md`](rq1_rq2_results.md):
   - **`9` RQ1 Core Runs:** `3` contrasting wild datasets (`FishWIO`, `FRGT`, `FjordFish Wild`) × `3` frozen vision backbones (`dinov3_vitb16`, `dinov3_vith16plus`, `bioclip25_vith14`).
   - **`4` RQ1 Focused Ablations:** Paired `FRGT`-only foreground-mask tests (`R10` on `ViT-B/16`, `R10b` on `ViT-H+/16`) + paired `FishWIO` token-pooling tests (`R11` on `ViT-B/16`, `R11b` on `ViT-H+/16`).
   - **`6` RQ2 Cross-Dataset & Baltic `HODOR` Dry-Run Audits:** `4` shared-species `OzFish + FishWIO` (`20` species, `600` crops) fairness runs across `dinov3_vith16plus` & `bioclip25_vith14` (native `R12`/`R12b` vs. `64px` `R13`/`R13b`) + `2` `FjordFish Wild + Grounding DINO`-cropped `HODOR` (`Kiel Fjord` Baltic proxy) OOD runs (`R14`, `R15`), ready to re-run identically when partner `SCHUFI` arrives.

### Master Lean Experiment Matrix (Compiled Results in [`docs/rq1_rq2_results.md`](rq1_rq2_results.md))

| Run ID | Research Question | Dataset(s) & Sample Scope | Backbone & Pooling | Key Experimental Controls | Status | Verified Output Folder |
| :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| **`R01`** | **RQ1 Core** | `FishWIO` (tropical reef, `900` crops, `30` species, `20–30`/sp) | `dinov3_vitb16` (`cls`, `768-D`) | `<=5` crops/video, box crops | **Done** (`High-D Ward V=0.809`, `UMAP HDBSCAN V=0.837`) | `outputs/{metrics,visual_atlas}/fishwio_dinov3_demo/` |
| **`R02`** | **RQ1 Core** | `FRGT` (Taiwan coral reef, `456` crops, `23` classes, `<=20`/cls) | `dinov3_vitb16` (`cls`, `768-D`) | `<=5` crops/video, unmasked (`mask=false`) | **Done** (`High-D Ward V=0.795`, `UMAP HDBSCAN V=0.823`) | `outputs/{metrics,visual_atlas}/frgt_smoke_test/` |
| **`R03`** | **RQ1 Core** | `FjordFish Wild` (Nordic cold-water RUV, `690` crops, `13` species, `20–60`/sp) | `dinov3_vitb16` (`cls`, `768-D`) | `<=5` crops/video, wild-only | **Done** (`High-D Ward V=0.354`, `UMAP HDBSCAN V=0.032`) | `outputs/{metrics,visual_atlas}/r03_fjordfish_dinov3_vitb16/` |
| **`R04`** | **RQ1 Core** | `FishWIO` (`900` crops, exact `R01` subset) | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | Same manifest as `R01` | **Done** (`High-D Ward V=0.737`, `UMAP HDBSCAN V=0.718`) | `outputs/{metrics,visual_atlas}/r04_fishwio_dinov3_vith16plus/` |
| **`R05`** | **RQ1 Core** | `FRGT` (`456` crops, exact `R02` subset) | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | Same manifest as `R02` | **Done** (`High-D Ward V=0.760`, `UMAP HDBSCAN V=0.748`) | `outputs/{metrics,visual_atlas}/r05_frgt_dinov3_vith16plus/` |
| **`R06`** | **RQ1 Core** | `FjordFish Wild` (`690` crops, exact `R03` subset) | `dinov3_vith16plus` (`cls`, `1280-D`, `bfloat16`) | Same manifest as `R03` | **Done** (`High-D Ward V=0.536`, `UMAP HDBSCAN V=0.503`) | `outputs/{metrics,visual_atlas}/r06_fjordfish_dinov3_vith16plus/` |
| **`R07`** | **RQ1 Core** | `FishWIO` (`900` crops, exact `R01` subset) | `bioclip25_vith14` (`cls`, `1024-D`) | Same manifest as `R01` | **Done** (`High-D Ward V=0.730`, `UMAP HDBSCAN V=0.740`) | `outputs/{metrics,visual_atlas}/r07_fishwio_bioclip25/` |
| **`R08`** | **RQ1 Core** | `FRGT` (`456` crops, exact `R02` subset) | `bioclip25_vith14` (`cls`, `1024-D`) | Same manifest as `R02` | **Done** (`High-D Ward V=0.854`, `UMAP HDBSCAN V=0.847`) | `outputs/{metrics,visual_atlas}/r08_frgt_bioclip25/` |
| **`R09`** | **RQ1 Core** | `FjordFish Wild` (`690` crops, exact `R03` subset) | `bioclip25_vith14` (`cls`, `1024-D`) | Same manifest as `R03` | **Done** (`High-D Ward V=0.392`, `UMAP HDBSCAN V=0.388`) | `outputs/{metrics,visual_atlas}/r09_fjordfish_bioclip25/` |
| **`R10`/`R10b`** | **RQ1 Ablation** | `FRGT` (binary masks, `456` crops, exact `R02`/`R05` subset) | `dinov3_vitb16` / `dinov3_vith16plus` (`cls`) | `use_foreground_mask: true` vs. `false` | **Done** (`ViT-B: 0.795->0.673`, `ViT-H+: 0.760->0.766`) | `outputs/{metrics,visual_atlas}/r10*_frgt_masked_*/` |
| **`R11`/`R11b`** | **RQ1 Ablation** | `FishWIO` (`900` crops, exact `R01`/`R04` subset) | `dinov3_vitb16` / `dinov3_vith16plus` | `pooling: patch_mean` vs. `cls` | **Done** (`ViT-B: 0.809->0.653`, `ViT-H+: 0.737->0.654`) | `outputs/{metrics,visual_atlas}/r11*_fishwio_patchmean_*/` |
| **`R12`/`R12b`** | **RQ2 Step 1** | `OzFish + FishWIO` (`20` shared species, `600` crops, `15`/sp/ds) | `dinov3_vith16plus` / `bioclip25_vith14` (`cls`) | **Native resolution** (`equalize_resolution: null`) | **Done** (`Top1: 52.2% / 60.2%`, `Entropy: 0.630 / 0.830`) | `outputs/{metrics,visual_atlas}/r12*_rq2_shared_native_*/` |
| **`R13`/`R13b`** | **RQ2 Step 1** | Identical `OzFish + FishWIO` `600`-crop shared pool | `dinov3_vith16plus` / `bioclip25_vith14` (`cls`) | **`equalize_resolution: 64`** (fairness control) | **Done** (`Top1: 60.2% / 73.3%`, `Entropy: 0.730 / 0.774`) | `outputs/{metrics,visual_atlas}/r13*_rq2_shared_64px_*/` |
| **`R14`/`R15`** | **RQ2 Proxy** | `FjordFish Wild` (`690` ref) + cropped `HODOR` (`99` Baltic query) | `dinov3_vith16plus` / `bioclip25_vith14` (`cls`) | `Grounding DINO` (`conf=0.25`) + frozen `openTSNE`; pending `SCHUFI` swap-in | **Done (HODOR Proxy)** (`Gadus Top1: 81.7% / 53.7%`, `OOD: 0.659 / 0.337`) | `outputs/{metrics,visual_atlas}/r14_r15_rq2_hodor_proxy_*/` |

> **Pre-Run Model Selection Check (Not Counted as a Separate Dataset Sweep):** Before locking `R04–R06`, run a quick single check on the cached `900`-crop `FishWIO` subset comparing `dinov3_vitl16` (`1024-D`) vs. `dinov3_vith16plus` (`1280-D`), and pick **one** larger `DINOv3` model. Similarly, inspect `20–50` Baltic frames side by side to lock **one** detector (`Grounding DINO` or `FishDet-M`) in `cropping.detector` before running `R14–R15`.
>
> **Intentionally Excluded Scope (Under Lean Plan):** `AquaticCLIP`, `DINOv3-7B`, full `50k+`-crop sweeps, `OBSEA` (cited in literature only), `Macro-F1` long-tail classification, and separate `Family -> Genus -> Species` taxonomy-depth sweeps are omitted so every run ties cleanly to a single thesis question.

---

## 2. What Results & Files Are Collected Per Run?

Every run executed via `python scripts/run_pipeline.py --config <yaml>` saves four deterministic artifact groups:

1. **Cached High-D Embeddings (`outputs/embeddings/*.npz`):**  
   L2-normalized feature vectors saved by SHA-256 cache key `(backbone, pooling, image_size, l2_normalize, use_foreground_mask, equalize_resolution, ordered_image_ids)` so clustering, DR, and explorer UI updates rerun in seconds without re-encoding images.
2. **Master Summary JSON (`outputs/metrics/<run>/summary.json`):**  
   Stores run metadata (`backbone`, `pooling`, `num_samples`, `embedding_dim`, cache path) plus all **High-D `RQ2` summary metrics** (`mean_normalized_dataset_entropy`, `mean_same_dataset_neighbor_rate`, `cross_dataset_species_match`, `mean_self_knn_ood`, and `mean_schufi_vs_open_ood` when `schufi` rows are present).
3. **CSV Metric Tables (`outputs/metrics/<run>/`):**
   - `clustering_metrics.csv`: One row per `(space, method)` covering **both High-D (`high_dim`) and 2-D (`pca`, `tsne`, `umap`)** across `hdbscan`, `ward`, `kmeans`, and `gmm`.
   - `projection_metrics.csv`: One row per `(seed, reduction)` measuring how faithfully `pca`, `tsne`, and `umap` preserve original High-D neighborhoods.
4. **Visual Outputs (`outputs/visual_atlas/<run>/`):**
   - `explorer/index.html` (+ `thumbs/` `.webp` crops & FRGT mask thumbnails): Interactive Markoff-style Visual Atlas with **`2-D Projection`** (`HDBSCAN`, `WARD`, `KMEANS`, `GMM`) vs. **`High-D Space`** (`HIGH_DIM_HDBSCAN`, `HIGH_DIM_WARD`, `HIGH_DIM_KMEANS`, `HIGH_DIM_GMM`) dropdown, live **`V-Measure (High-D)` / `(2-D)`** KPI cards, Distortion & OOD color overlays, FRGT `Original` vs. `Masked` toggle, and **Top-5 High-D Nearest Neighbors**.
   - `figures/*.png`: 300-DPI static thesis figures (`map_*`, `thumbnails_*`, `composition_*`, `projection_quality.png`, `rq2_diagnostics.png`, `ward_dendrogram.png`, `ksweep_high_dim.png`).

### Every Metric Collected (Plain-English Guide)

| Metric (Exact Column/Key) | What It Measures in Plain English | Space | Better Direction | Used to Answer |
| :--- | :--- | :---: | :---: | :---: |
| **`v_measure`** (`homogeneity` + `completeness`) | Main cluster accuracy: balances *Homogeneity* (each cluster holds one true species) and *Completeness* (each species stays in one cluster). | High-D & 2-D | Higher (`1.0`) | **RQ1 Core & Ablations** |
| **`ari`** (Adjusted Rand Index) | Pairwise agreement between predicted clusters and true species after removing random chance. Punishes over-splitting fine species harder than `V-Measure`. | High-D & 2-D | Higher (`1.0`) | **RQ1 Core & Ablations** |
| **`ami`** (Adjusted Mutual Info) | Mutual information between clusters and species corrected for random grouping; fair when species counts differ across datasets. | High-D & 2-D | Higher (`1.0`) | **RQ1 Core** |
| **`n_clusters`**, **`noise_fraction`** | Number of density groups HDBSCAN discovers automatically and % of unclear fish set aside as `Noise (-1)`. | High-D & 2-D | Match true species; lower noise in 2-D | **RQ1 + Unknown-k Check** |
| **`silhouette`**, **`dbcv`** | **Label-free** cluster quality auto-logged on every run (`dbcv` computed on `<=10-D` maps; `NaN` in High-D). `calinski_harabasz` and `davies_bouldin` are also logged automatically. | 2-D (`dbcv`); High-D & 2-D (`silhouette`) | Higher (`1.0`) (`DB` lower) | **Verify trustworthiness without labels before SCHUFI** |
| **`trustworthiness` ($T$)** | Are nearby dots in the 2-D plot actually neighbors in High-D? Low $T$ means the 2-D plot created **false neighbors**. | High-D vs. 2-D | Higher (`-> 1.0`) | **2-D Fidelity Audit** |
| **`continuity` ($C$)** | Did real High-D neighbors stay together in the 2-D plot? Low $C$ means the 2-D plot **tore real groups apart**. | High-D vs. 2-D | Higher (`-> 1.0`) | **2-D Fidelity Audit** |
| **`mean_neighborhood_jaccard`**, **`per_point_distortion`** | Overlap fraction between High-D and 2-D $k$-nearest neighbors (`0` distortion = perfect agreement; `1` = distorted dot). | Per-sample & mean | Higher Jaccard; lower distortion | **2-D Fidelity + Atlas inspection** |
| **`mean_normalized_dataset_entropy`** | Do shared species from different cameras mix inside High-D neighborhoods (`1.0` = well-mixed, `0.0` = isolated camera pockets)? | **Strictly High-D** | Higher on shared species | **RQ2 Bridge (`R12` vs. `R13`)** |
| **`mean_same_dataset_neighbor_rate`** | % of a fish's $k$ High-D neighbors that come from the *same* dataset (high even when species overlap = camera/domain bias). | **Strictly High-D** | Lower (`~1/D` ideal on shared pool) | **RQ2 Bridge (`R12` vs. `R13`)** |
| **`top1_cross_dataset_accuracy`**, **`knn_cross_dataset_precision`** | Looking strictly across *other* datasets, how often is a fish's closest (or $k$-nearest) High-D neighbor the **exact same species**? | **Strictly High-D** | Higher (`1.0`) | **RQ2 Cross-Camera Species Match** |
| **`mean_schufi_vs_open_ood`**, **`mean_self_knn_ood`** | Mean High-D cosine distance (`1 - cos_sim`) from each fish (e.g., cropped `SCHUFI`) to its $k$ closest known open-dataset fish. | **Strictly High-D** | Low = known lookalike; High = outlier/novel/degraded | **RQ2 Baltic SCHUFI Outlier Detection** |

> **Visual Quality Cues Inspected Jointly in the Atlas (RQ2 Step 4):** Alongside automatic High-D OOD scores and Top-5 High-D neighbors, supervisor/biologist inspection checks visual cues on each flagged `SCHUFI` thumbnail — **sharpness/motion blur, turbidity/contrast, brightness, green/blue Baltic water cast, and bounding-box crop size** — to separate recording artifacts from genuinely novel Baltic species.

---

## 3. How Results Will Be Compared & Reviewed to Answer RQ1 and RQ2

Once all `15` runs finish, results are organized into **4 thesis comparison tables** (built directly from `outputs/metrics/*/clustering_metrics.csv`, `projection_metrics.csv`, and `summary.json`) and reviewed jointly across three validation passes.

### Thesis Reporting Structure (4 Core Tables)

| Thesis Table | Runs Compared | Metrics & Columns Reported |
| :--- | :--- | :--- |
| **Table 1 — RQ1 Zero-Shot Transfer Matrix (`3 × 3`)** | `R01–R09` | `V-Measure`, `ARI`, `AMI`, HDBSCAN `n_clusters` / `noise_fraction`, `High-D Ward` vs. best `2-D` (`UMAP`/`t-SNE`) across backbones and datasets |
| **Table 2 — RQ1 Focused Design Ablations** | `R01`, `R02`, `R10`, `R11` | `ΔV-Measure` & `ΔARI` for **FRGT-only foreground masks** (`R10` vs. `R02`) and **`cls` vs. `patch_mean` pooling** (`R11` vs. `R01`) |
| **Table 3 — 2-D Projection Fidelity & Label-Free Validation** | `R01–R11` | `Trustworthiness (T)`, `Continuity (C)`, `Neighborhood Jaccard` across `PCA` / `openTSNE` / `UMAP`, plus rank agreement between label-free (`DBCV`, `Silhouette`) and supervised `V-Measure`, and `HIGH_DIM_WARD` vs. `2-D` |
| **Table 4 — RQ2 Cross-Dataset Fairness & Baltic `SCHUFI` Transfer** | `R12–R15` | `mean_normalized_dataset_entropy`, `mean_same_dataset_neighbor_rate`, `top1_cross_dataset_accuracy`, `knn_cross_dataset_precision` (`Native` vs. `64px`), plus `SCHUFI` High-D k-NN `OOD` breakdown and biologist Atlas audit |

### Review Workflow to Answer RQ1 (Transfer to Wild Fish)

1. **Backbone & Pretraining Comparison (`R01–R09`):** Compare self-supervised `DINOv3` (`ViT-B/16` + selected larger `DINOv3`) against taxonomy-aligned `BioCLIP 2` across all three distinct marine habitats (`FishWIO`, `FRGT`, and `OzFish` / `FjordFish Wild`). A backbone wins `RQ1` only if its advantage in `V-Measure`, `ARI`, and `AMI` holds across habitats rather than overfitting to one clean reef dataset.
2. **Clustering & Projection Fidelity Audit (`Table 3`):**
   - Check that nonlinear projections (`openTSNE`, `UMAP`) score high on both `Trustworthiness` and `Continuity` (e.g., `> 0.90`, vs. linear `PCA`) before trusting any visual cluster boundary.
   - Compare `HIGH_DIM_WARD` / `HIGH_DIM_HDBSCAN` directly against 2-D `UMAP`/`t-SNE` clusters in `clustering_metrics.csv` and the Interactive Visual Atlas (`V-Measure (High-D)` vs. `V-Measure (2-D)`). Note where `High-D HDBSCAN` marks high noise and why 2-D density vs. High-D hierarchical Ward complement each other.
3. **Label-Free Trust Check for Unlabeled Data:** Verify across `R01–R09` whether higher `DBCV` (2-D) and `Silhouette` correspond to higher ground-truth `V-Measure`. This calibrates how reliably those label-free scores can be read on unlabeled `SCHUFI` targets in `RQ2`.
4. **Ablation Decisions (`R10–R11`):**
   - Check `R10` (`FRGT` masked vs. unmasked): does stripping the coral reef background improve species separation, or do tight fish-box crops already suffice?
   - Check `R11` (`cls` vs. `patch_mean`): does averaging spatial patches help or hurt? Keep the stronger pooling for `RQ2`.

### Review Workflow to Answer RQ2 (Simple 4-Step Baltic `SCHUFI` & Cross-Dataset Review)

RQ2 follows a clean 4-step workflow that separates **resolution artifacts**, **camera/water differences**, and **novel Baltic species**:

1. **Step 1 — Check Shared-Species Mixing Under Equal Resolution (`R12` vs. `R13`):**  
   Compare High-D `mean_normalized_dataset_entropy`, `mean_same_dataset_neighbor_rate`, and `top1_cross_dataset_accuracy` / `knn_cross_dataset_precision` before (`R12` native) and after (`R13` `64px` resolution equalization).
   - *Interpretation rule:* If `64px` substantially raises mixing entropy and drops same-dataset neighbor rate, resolution differences were separating datasets artificially. If datasets still separate strongly at `64px`, true underwater domain shift (camera optics, water color, turbidity, background) is responsible.
2. **Step 2 — Place Cropped `SCHUFI` onto the Frozen Open Map (`R14`, `R15`):**  
   Crop `SCHUFI` frames once using the locked detector (`Grounding DINO` or `FishDet-M`), project them out-of-sample onto the frozen open-dataset `openTSNE` map (`transform_new_points`), and check in `High-D` which known open-ocean/Baltic species (`HODOR`, `FjordFish Wild`, etc.) sit closest (`Top-5 High-D Neighbors`).
3. **Step 3 — Flag Outliers Automatically via High-D k-NN OOD (`R14`, `R15`):**  
   Rank `SCHUFI` samples by High-D cosine k-NN OOD distance (`compute_knn_ood_scores` + `rq2_diagnostics.png`). Low-OOD points match reference species morphologies; top-OOD points represent unfamiliar appearances.
4. **Step 4 — Joint Supervisor & Marine-Biologist Visual Atlas Audit (`R14`, `R15`):**  
   Open `explorer/index.html` (overlaying **`OOD Score`**, **`Projection Distortion`**, and **`HIGH_DIM_WARD` / `HIGH_DIM_HDBSCAN`**) together with Rostock (`SCHUFI`) and OVGU supervisors and sort every high-OOD `SCHUFI` crop into one of two transparent categories:
   - **(a) Quality / Water Artifact:** blurry motion, turbid water, tiny/partial crop, harsh green/blue Baltic cast explaining why the point sits alone.
   - **(b) Genuine Baltic Species / Novel Appearance:** sharp, well-cropped fish consistently isolated from reference species (candidate Baltic taxon missing from open maps, or true regional morph difference).

---

## 4. Local Dataset Readiness Status

*Status reflects local storage under `data/raw/` (`10` defined sources).*

| Dataset Key | Source | Role | Local Disk Status | Verified Notes |
| :--- | :--- | :--- | :---: | :--- |
| `frgt` | Fish4Knowledge GT | RQ1 + **FRGT-only mask ablation** (`R02`, `R10`) | `[LOCAL]` | `27,370` crops + `27,370` binary masks (`23` classes) |
| `ozfish` | AIMS BRUVS | RQ1 + RQ2 shared-species bridge | `[LOCAL]` | `80,823` crops; stereo `_L`/`_R` grouping supported |
| `fishwio` | W. Indian Ocean Reef | RQ1 (`R01`, `R04`, `R07`, `R11`) + RQ2 bridge | `[LOCAL]` | `114,687` fish crops (`_`-prefixed habitats excluded) |
| `mediterranean` | DeepEcoMar YOLO | RQ1 / RQ2 cross-dataset shared species | `[LOCAL]` | `~1,590` frames, `~18,500` YOLO boxes (`25` classes) |
| `fjordfish_wild` | Zenodo `17950781` | RQ1 cold-water candidate + RQ2 Baltic bridge | `[LOCAL]` | `5,520` wild fish boxes across `2,538` unique RUV frames (`4,987` species-level across `16` Latin binomials; automatically excludes `430` IMR Flødevigen `2448x2048` mesocosm cod frames [`579` boxes] & `249` non-fish decapod boxes) |
| `hodor` | PANGAEA `980000` | RQ2 Baltic Sea reference (`Kiel Fjord`) | `[LOCAL]` | `300` frames from `25` fish-active sequences (`239 MB` on disk) across `7` Baltic taxa (`Gadus morhua`, `Pleuronectes platessa`, `Scomber scombrus`, `Trachurus trachurus`, `Clupeidae`, `Salmonidae`, `Syngnathinae`); sequence-level taxon folders, requires cropping via `scripts/crop_schufi_frames.py` |
| `brackish` | Kaggle AAU Brackish | Auxiliary optical / turbidity reference | `[LOCAL]` | `15,084` turbid frames; coarse fish tags only |
| `deepfish` | DeepFish Classification | Auxiliary habitat presence reference | `[LOCAL]` | Positive habitat frames (`labels == 1`) |
| `fishinturbidwater` | Estuarine turbid video | Auxiliary turbidity stress test | `[LOCAL]` | `51` turbid estuarine videos |
| `schufi` | Univ. of Rostock / SCHUFI | **Target Baltic evaluation (`R14`, `R15`)** | `[MISSING — PARTNER]` | Manual partner handoff required; cannot be auto-downloaded |
