# Advisor's learned-affinity model on Li et al. 14-bus (2026-11-29)

Model: `src/fdia/affinity.py` (slides 5–6). Per layer, a learned pairwise affinity
$S_{ij} = \mathrm{softmax}_{j \in N(i)}\, \mathrm{act}(a^\top[W_1 h_i \Vert W_2 h_j])$ picks each bus's
top-k buses (k = 4) to form its hyperedge (soft membership weights $S_{ij}$). Each bus then attends
over the hyperedges that contain it ($h_u = \sigma(\sum_e \beta_{eu} Q z_e)$), with a residual update.
Same protocol and seeds as the HGNN/DHGNN summaries (seeds 1–3; seed 0 used for development).

## ROC-AUC / PR-AUC (mean over 3 seeds; std ≤ 0.003 / 0.005)

| Model | Single node + topology | Multi node + topology |
|---|---|---|
| GGNN | 0.982 / 0.936 | 0.983 / 0.957 |
| DHGNN, physical stars | 0.977 / 0.920 | 0.979 / 0.947 |
| **Slide 5 as written** (GAT form, ReLU, N(i) = physical neighbours, + star hyperedges) | **0.975 / 0.908** | **0.975 / 0.935** |
| Same, without star hyperedges | 0.976 / 0.911 | 0.976 / 0.938 |
| GAT form, LeakyReLU, N(i) = **all buses** | 0.961 / 0.869 | 0.963 / 0.908 |
| GATv2 form, LeakyReLU, N(i) = all buses | 0.966 / 0.882 | 0.968 / 0.916 |
| GATv2 form, LeakyReLU, N(i) = 3-hop | 0.965 / 0.879 | 0.966 / 0.914 |
| DHGNN, full (kNN + k-means + stars) | 0.973 / 0.909 | 0.972 / 0.931 |
| HGNN | 0.965 / 0.877 | 0.968 / 0.920 |

Training time: 64–84 s per run (DHGNN 90–210 s, HGNN 20–40 s).

## Findings

1. **The slide-5 model as written works well.** It beats HGNN (+1.0 / +0.7 ROC-AUC), is level with
   DHGNN, and is within 0.8 ROC-AUC points of GGNN (PR-AUC 2.2–2.8 behind).
2. **The physical star hyperedge adds nothing on top.** With N(i) = physical neighbours, the
   affinity already ranks the neighbours, so the extra star hyperedge is redundant (±0.1).
3. **N(i) = all buses is worse by 0.7–1.4 ROC-AUC points,** and the GAT form is the weakest variant
   there (−1.2 to −1.4). This is the static-attention issue: with N(i) = all buses, every bus picks the same
   top-k (`tests/test_affinity.py`, plan §2.4 point 4).
4. **GATv2 recovers part of the loss** (+0.5 ROC-AUC over GAT with all buses) but does not make the
   non-local version competitive. Neither does a 3-hop candidate set.
5. Same picture as HGNN and DHGNN: **on 14 buses with local attacks, local groups win.** Whether a
   learned non-local affinity helps on a larger grid is the open question for the 118-bus data.

Caveat: with N(i) = physical neighbours on 14 buses (max degree 5), top-4-by-affinity is close to
"all neighbours, weighted by a learned affinity". It is a learned, attention-weighted star more than
a non-local hyperedge. The 118-bus grid (more neighbours, more distant correlations) is where the
design choices for N(i) can really separate.

## Provenance

Code `6554adb` plus the then-uncommitted `affinity.py` and its registration in `models.py`, which are
committed unchanged right after this run (the results JSONs therefore report `git_dirty: true`).
