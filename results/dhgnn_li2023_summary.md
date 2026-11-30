# DHGNN on Li et al. 14-bus: confirmatory run (2026-11-29)

Same protocol and seeds as `hgnn_li2023_summary.md` (Li et al. split 67.5/7.5/25, per-bus scaling,
≤150 epochs, validation-tuned threshold, **seeds 1–3**; seed 0 was used to choose settings). The two
topology-change scenarios. Baseline and HGNN rows are from `hgnn_li2023_{single_topo,multi_topo}.json`
(identical data, split and seeds). DHGNN settings: 4 k-means clusters, ≤6 members per hyperedge, k = 4.

## ROC-AUC / PR-AUC (mean ± std over 3 seeds)

| Model | Single node + topology | Multi node + topology |
|---|---|---|
| GCN | 0.808 ± 0.004 / 0.446 ± 0.010 | 0.840 ± 0.004 / 0.613 ± 0.002 |
| **GGNN** | **0.982 ± 0.002 / 0.936 ± 0.002** | **0.983 ± 0.000 / 0.957 ± 0.001** |
| GGNN + GAT | 0.982 ± 0.002 / 0.920 ± 0.012 | 0.980 ± 0.003 / 0.945 ± 0.009 |
| HGNN (1-hop stars) | 0.965 ± 0.002 / 0.877 ± 0.005 | 0.968 ± 0.002 / 0.920 ± 0.002 |
| HGNN + 2-hop + kNN hyperedges | 0.934 ± 0.002 / 0.796 ± 0.002 | 0.950 ± 0.002 / 0.880 ± 0.001 |
| DHGNN (kNN + k-means + stars) | 0.973 ± 0.000 / 0.909 ± 0.005 | 0.972 ± 0.003 / 0.931 ± 0.007 |
| **DHGNN, physical stars only** | **0.977 ± 0.002 / 0.920 ± 0.007** | **0.979 ± 0.002 / 0.947 ± 0.005** |
| DHGNN without hyperedge attention | 0.958 ± 0.002 / 0.864 ± 0.007 | 0.958 ± 0.001 / 0.901 ± 0.001 |

Top-1 localization: DHGNN stars-only 0.981 / 0.997, GGNN 0.984 / 0.998, HGNN 0.958 / 0.991.

## Findings

1. **DHGNN beats HGNN** in both scenarios (ROC-AUC +0.8 / +0.4, PR-AUC +3.2 / +1.1 for the full
   model). Plan's Phase 4 exit criterion ("beats HGNN on ≥ 1 topology-change scenario") is met.
2. **Hyperedge attention matters** (advisor's slide 6, β). Removing it costs 1.4–1.5 ROC-AUC and
   3–4.5 PR-AUC points in both scenarios, and drops DHGNN below HGNN.
3. **Attention shrinks the cost of non-local hyperedges but does not remove it.** Adding non-local
   hyperedges (kNN, k-means) costs HGNN 3.1 / 1.8 ROC-AUC points, but costs DHGNN only 0.4 / 0.7.
   Non-local groups are still a net cost, not a gain, on this 14-bus data with local attacks.
4. **DHGNN with physical stars essentially matches GGNN.** It's within 0.5 ROC-AUC and 1.0–1.6
   PR-AUC points, inside the plan's 2-point bar on both metrics (F1: 2.2–3.4 behind). With one
   hyperedge per bus, attention has nothing to choose between, so the gain over HGNN comes from the
   vertex convolution. It orders each bus's neighbours by similarity and learns from that order,
   which gives a direct "how far does this bus sit from its neighbours" signal.
5. **Cost.** DHGNN trains about 4–8× slower than HGNN (per-layer k-means and the per-hyperedge
   vertex convolution): 90–210 s per run here vs 20–40 s.

## Provenance note

Both runs used code `13ac839`. The multi-topology JSON reports `git_dirty: true`: that run loaded
its code at 20:27, and the flag reflects later uncommitted edits (registering the affinity model in
`models.py`, ~20:40), which happened while it was still training. The single-topology run is clean.
