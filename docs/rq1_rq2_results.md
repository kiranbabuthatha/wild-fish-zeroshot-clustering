# Lean Plan RQ1 & RQ2 Empirical Results (`RQ1_RQ2_tests`)

Auto-generated from verified pipeline artifacts under `outputs/metrics/`.

## 1. RQ1 Backbone Benchmark Across Three Wild Marine Domains

| run_id | dataset | backbone | n_samples | embedding_dim | ward_hd_v | ward_hd_ari | best_fixed_hd_method | best_fixed_hd_v | hdb_umap_v | hdb_umap_ari | hdb_umap_clusters | hdb_umap_noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R08 | FRGT | bioclip25_vith14 | 456 | 1024 | 0.8535 | 0.6670 | ward | 0.8535 | 0.8474 | 0.6595 | 29 | 0.110 |
| R02 | FRGT | dinov3_vitb16 | 456 | 768 | 0.7948 | 0.5732 | ward | 0.7948 | 0.8229 | 0.6261 | 27 | 0.061 |
| R05 | FRGT | dinov3_vith16plus | 456 | 1280 | 0.7603 | 0.5326 | ward | 0.7603 | 0.7483 | 0.4443 | 30 | 0.132 |
| R07 | FishWIO | bioclip25_vith14 | 900 | 1024 | 0.7304 | 0.4173 | ward | 0.7304 | 0.7402 | 0.4188 | 32 | 0.130 |
| R01 | FishWIO | dinov3_vitb16 | 900 | 768 | 0.8088 | 0.6004 | ward | 0.8088 | 0.8373 | 0.6464 | 31 | 0.106 |
| R04 | FishWIO | dinov3_vith16plus | 900 | 1280 | 0.7371 | 0.4648 | ward | 0.7371 | 0.7176 | 0.3198 | 16 | 0.059 |
| R09 | FjordFish Wild | bioclip25_vith14 | 690 | 1024 | 0.3920 | 0.1969 | ward | 0.3920 | 0.3875 | 0.1489 | 13 | 0.296 |
| R03 | FjordFish Wild | dinov3_vitb16 | 690 | 768 | 0.3540 | 0.1683 | ward | 0.3540 | 0.0316 | 0.0027 | 2 | 0.000 |
| R06 | FjordFish Wild | dinov3_vith16plus | 690 | 1280 | 0.5359 | 0.3222 | ward | 0.5359 | 0.5029 | 0.1862 | 5 | 0.004 |

## 2. Ablations: Foreground Mask (`FRGT`) & Token Pooling (`FishWIO`)

| run_id | dataset | backbone | condition | pooling | ward_hd_v | ward_hd_ari | best_fixed_hd_method | best_fixed_hd_v | hdb_umap_v | hdb_umap_noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R02 | FRGT | dinov3_vitb16 | Native box CLS | cls | 0.7948 | 0.5732 | ward | 0.7948 | 0.8229 | 0.061 |
| R10 | FRGT | dinov3_vitb16 | Foreground mask ON | cls | 0.6727 | 0.3772 | ward | 0.6727 | 0.6799 | 0.066 |
| R05 | FRGT | dinov3_vith16plus | Native box CLS | cls | 0.7603 | 0.5326 | ward | 0.7603 | 0.7483 | 0.132 |
| R10b | FRGT | dinov3_vith16plus | Foreground mask ON | cls | 0.7661 | 0.5248 | ward | 0.7661 | 0.7586 | 0.031 |
| R01 | FishWIO | dinov3_vitb16 | Native box CLS | cls | 0.8088 | 0.6004 | ward | 0.8088 | 0.8373 | 0.106 |
| R11 | FishWIO | dinov3_vitb16 | patch_mean pooling | patch_mean | 0.6530 | 0.3653 | ward | 0.6530 | 0.5875 | 0.048 |
| R04 | FishWIO | dinov3_vith16plus | Native box CLS | cls | 0.7371 | 0.4648 | ward | 0.7371 | 0.7176 | 0.059 |
| R11b | FishWIO | dinov3_vith16plus | patch_mean pooling | patch_mean | 0.6537 | 0.3474 | gmm | 0.6546 | 0.6467 | 0.124 |

## 3. RQ2 Domain Shift, Resolution Equalization (`64px`), and `HODOR` Baltic OOD Dry Run

| run_id | dataset | backbone | condition | n_samples | ward_hd_v | hdb_umap_v | rq2_entropy | rq2_same_ds_rate | rq2_top1_cross_acc | rq2_knn_cross_prec | rq2_query_ood_mean | rq2_ref_ood_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R12 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | Native resolution | 600 | 0.5786 | 0.5856 | 0.6299 | 0.7074 | 0.5217 | 0.3324 | — | — |
| R12b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | Native resolution | 600 | 0.6430 | 0.6022 | 0.8301 | 0.6460 | 0.6017 | 0.3966 | — | — |
| R13 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | 64px fair control | 600 | 0.6232 | 0.6139 | 0.7300 | 0.6816 | 0.6017 | 0.3923 | — | — |
| R13b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | 64px fair control | 600 | 0.7594 | 0.7738 | 0.7736 | 0.6628 | 0.7333 | 0.5058 | — | — |
| R14 | FjordFish Wild + HODOR (query) | dinov3_vith16plus | Baltic OOD dry run | 789 | 0.5637 | 0.4578 | 0.0575 | 0.9797 | 0.8171 | 0.5756 | 0.6589 | 0.2973 |
| R15 | FjordFish Wild + HODOR (query) | bioclip25_vith14 | Baltic OOD dry run | 789 | 0.4696 | 0.3836 | 0.0078 | 0.9970 | 0.5366 | 0.3959 | 0.3373 | 0.2438 |

### `HODOR` Query Nearest-Reference Species Summary

- **`R14` (`dinov3_vith16plus`)**: `99` cropped `HODOR` boxes vs `690` `FjordFish Wild` boxes -> query kNN OOD = `0.6589` (p90 `0.7892`) vs reference self-OOD `0.2973`; shared `Gadus morhua` Top-1 cross-dataset match = `0.8171`; top-3 nearest reference species: Pollachius virens (33), Gadus morhua (23), Pomatoschistus flavescens (18).
- **`R15` (`bioclip25_vith14`)**: `99` cropped `HODOR` boxes vs `690` `FjordFish Wild` boxes -> query kNN OOD = `0.3373` (p90 `0.4062`) vs reference self-OOD `0.2438`; shared `Gadus morhua` Top-1 cross-dataset match = `0.5366`; top-3 nearest reference species: Pollachius virens (41), Pomatoschistus flavescens (27), Labrus mixtus (12).

## 4. Projection Fidelity (`PCA` vs `t-SNE` vs `UMAP`)

| run_id | dataset | backbone | condition | reduction | trustworthiness | continuity | mean_neighborhood_jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R01 | FishWIO | dinov3_vitb16 | Native box CLS | pca | 0.7387 | 0.8762 | 0.1022 |
| R01 | FishWIO | dinov3_vitb16 | Native box CLS | tsne | 0.9675 | 0.9503 | 0.4884 |
| R01 | FishWIO | dinov3_vitb16 | Native box CLS | umap | 0.9604 | 0.9497 | 0.4333 |
| R02 | FRGT | dinov3_vitb16 | Native box CLS | pca | 0.8004 | 0.9084 | 0.1445 |
| R02 | FRGT | dinov3_vitb16 | Native box CLS | tsne | 0.9760 | 0.9687 | 0.5303 |
| R02 | FRGT | dinov3_vitb16 | Native box CLS | umap | 0.9636 | 0.9657 | 0.4864 |
| R03 | FjordFish Wild | dinov3_vitb16 | Native box CLS | pca | 0.8315 | 0.9037 | 0.1221 |
| R03 | FjordFish Wild | dinov3_vitb16 | Native box CLS | tsne | 0.9282 | 0.8998 | 0.3051 |
| R03 | FjordFish Wild | dinov3_vitb16 | Native box CLS | umap | 0.9187 | 0.9223 | 0.2711 |
| R04 | FishWIO | dinov3_vith16plus | Native box CLS | pca | 0.8794 | 0.9366 | 0.1359 |
| R04 | FishWIO | dinov3_vith16plus | Native box CLS | tsne | 0.9781 | 0.9692 | 0.4651 |
| R04 | FishWIO | dinov3_vith16plus | Native box CLS | umap | 0.9719 | 0.9691 | 0.4030 |
| R05 | FRGT | dinov3_vith16plus | Native box CLS | pca | 0.7959 | 0.9052 | 0.1551 |
| R05 | FRGT | dinov3_vith16plus | Native box CLS | tsne | 0.9736 | 0.9512 | 0.5451 |
| R05 | FRGT | dinov3_vith16plus | Native box CLS | umap | 0.9675 | 0.9588 | 0.4753 |
| R06 | FjordFish Wild | dinov3_vith16plus | Native box CLS | pca | 0.8743 | 0.9078 | 0.1359 |
| R06 | FjordFish Wild | dinov3_vith16plus | Native box CLS | tsne | 0.9559 | 0.9506 | 0.3681 |
| R06 | FjordFish Wild | dinov3_vith16plus | Native box CLS | umap | 0.9517 | 0.9504 | 0.3254 |
| R07 | FishWIO | bioclip25_vith14 | Native box CLS | pca | 0.7704 | 0.8818 | 0.1232 |
| R07 | FishWIO | bioclip25_vith14 | Native box CLS | tsne | 0.9823 | 0.9601 | 0.5591 |
| R07 | FishWIO | bioclip25_vith14 | Native box CLS | umap | 0.9797 | 0.9590 | 0.4990 |
| R08 | FRGT | bioclip25_vith14 | Native box CLS | pca | 0.7959 | 0.9110 | 0.1596 |
| R08 | FRGT | bioclip25_vith14 | Native box CLS | tsne | 0.9856 | 0.9761 | 0.6535 |
| R08 | FRGT | bioclip25_vith14 | Native box CLS | umap | 0.9860 | 0.9760 | 0.5863 |
| R09 | FjordFish Wild | bioclip25_vith14 | Native box CLS | pca | 0.8533 | 0.9142 | 0.1383 |
| R09 | FjordFish Wild | bioclip25_vith14 | Native box CLS | tsne | 0.9447 | 0.9394 | 0.3444 |
| R09 | FjordFish Wild | bioclip25_vith14 | Native box CLS | umap | 0.9365 | 0.9473 | 0.3141 |
| R10 | FRGT | dinov3_vitb16 | Foreground mask ON | pca | 0.7827 | 0.8691 | 0.0980 |
| R10 | FRGT | dinov3_vitb16 | Foreground mask ON | tsne | 0.9469 | 0.9136 | 0.4262 |
| R10 | FRGT | dinov3_vitb16 | Foreground mask ON | umap | 0.9364 | 0.9262 | 0.3890 |
| R10b | FRGT | dinov3_vith16plus | Foreground mask ON | pca | 0.8292 | 0.9193 | 0.1629 |
| R10b | FRGT | dinov3_vith16plus | Foreground mask ON | tsne | 0.9814 | 0.9690 | 0.5548 |
| R10b | FRGT | dinov3_vith16plus | Foreground mask ON | umap | 0.9745 | 0.9664 | 0.4799 |
| R11 | FishWIO | dinov3_vitb16 | patch_mean pooling | pca | 0.7844 | 0.8747 | 0.0726 |
| R11 | FishWIO | dinov3_vitb16 | patch_mean pooling | tsne | 0.9410 | 0.9128 | 0.3517 |
| R11 | FishWIO | dinov3_vitb16 | patch_mean pooling | umap | 0.9340 | 0.9154 | 0.3269 |
| R11b | FishWIO | dinov3_vith16plus | patch_mean pooling | pca | 0.8588 | 0.9449 | 0.1467 |
| R11b | FishWIO | dinov3_vith16plus | patch_mean pooling | tsne | 0.9805 | 0.9713 | 0.4471 |
| R11b | FishWIO | dinov3_vith16plus | patch_mean pooling | umap | 0.9715 | 0.9695 | 0.3890 |
| R12 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | Native resolution | pca | 0.8021 | 0.8951 | 0.1248 |
| R12 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | Native resolution | tsne | 0.9555 | 0.9435 | 0.3990 |
| R12 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | Native resolution | umap | 0.9423 | 0.9419 | 0.3537 |
| R12b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | Native resolution | pca | 0.7746 | 0.8864 | 0.1170 |
| R12b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | Native resolution | tsne | 0.9680 | 0.9343 | 0.4670 |
| R12b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | Native resolution | umap | 0.9624 | 0.9435 | 0.4462 |
| R13 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | 64px fair control | pca | 0.8450 | 0.9148 | 0.1385 |
| R13 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | 64px fair control | tsne | 0.9704 | 0.9623 | 0.4581 |
| R13 | OzFish+FishWIO (20 shared) | dinov3_vith16plus | 64px fair control | umap | 0.9602 | 0.9619 | 0.4025 |
| R13b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | 64px fair control | pca | 0.7805 | 0.9036 | 0.1383 |
| R13b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | 64px fair control | tsne | 0.9777 | 0.9634 | 0.5333 |
| R13b | OzFish+FishWIO (20 shared) | bioclip25_vith14 | 64px fair control | umap | 0.9727 | 0.9592 | 0.4813 |
| R14 | FjordFish Wild + HODOR (query) | dinov3_vith16plus | Baltic OOD dry run | pca | 0.8718 | 0.9081 | 0.1419 |
| R14 | FjordFish Wild + HODOR (query) | dinov3_vith16plus | Baltic OOD dry run | tsne | 0.9362 | 0.9370 | 0.3413 |
| R14 | FjordFish Wild + HODOR (query) | dinov3_vith16plus | Baltic OOD dry run | umap | 0.9517 | 0.9390 | 0.2966 |
| R15 | FjordFish Wild + HODOR (query) | bioclip25_vith14 | Baltic OOD dry run | pca | 0.8628 | 0.9214 | 0.1638 |
| R15 | FjordFish Wild + HODOR (query) | bioclip25_vith14 | Baltic OOD dry run | tsne | 0.9377 | 0.9357 | 0.3344 |
| R15 | FjordFish Wild + HODOR (query) | bioclip25_vith14 | Baltic OOD dry run | umap | 0.9305 | 0.9419 | 0.2854 |
