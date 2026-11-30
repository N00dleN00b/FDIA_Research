# HGNN on Li et al. 14-bus: confirmatory run (2026-11-29)

Li et al. (2023) protocol: 5,600 snapshots per scenario, stealthy a = Hc attacks at 20% strength,
67.5/7.5/25 split, per-bus scaling, up to 150 epochs (patience 20), validation-tuned threshold.
**Seeds 1–3** (seed 0 was used to choose HGNN's design, so it is excluded here). Mean ± std over
seeds. Full tables: `hgnn_li2023_{single,multi,single_topo,multi_topo}.md`. Code `cd255c4`.

## Main comparison (ROC-AUC / PR-AUC)

| Model | Single | Multi | Single + topology | Multi + topology |
|---|---|---|---|---|
| Location prior (no measurements) | 0.652 / 0.205 | 0.652 / 0.347 | 0.652 / 0.208 | 0.651 / 0.328 |
| MLP | 0.782 / 0.555 | 0.791 / 0.678 | 0.773 / 0.540 | 0.786 / 0.660 |
| CNN | 0.929 / 0.811 | 0.934 / 0.880 | 0.923 / 0.797 | 0.930 / 0.867 |
| GCN | 0.821 / 0.465 | 0.841 / 0.630 | 0.808 / 0.446 | 0.840 / 0.613 |
| **GGNN** | **0.986 / 0.952** | **0.987 / 0.968** | **0.982 / 0.936** | **0.983 / 0.957** |
| GGNN + GAT | 0.986 / 0.936 | 0.986 / 0.961 | 0.982 / 0.920 | 0.980 / 0.945 |
| **HGNN** | 0.971 / 0.898 | 0.975 / 0.938 | 0.965 / 0.877 | 0.968 / 0.920 |

All standard deviations ≤ 0.007 ROC-AUC and ≤ 0.013 PR-AUC (see full tables).

**Exit criterion (plan, Phase 3):** HGNN beats GCN ✅ (by 12.9–15.7 ROC-AUC points). Within 2 points
of GGNN: ✅ on ROC-AUC (1.2–1.6 behind in every scenario), ❌ on PR-AUC (3.0–5.9 behind) and
F1 (4.8–8.7 behind). **Partly met.**

## Ablations (change vs full HGNN, ROC-AUC / PR-AUC points, computed from the JSON means)

| Removed / changed | Single | Multi | Single + topo | Multi + topo | Verdict |
|---|---|---|---|---|---|
| No residual connection | −7.2 / −15.9 | −8.0 / −12.0 | −7.8 / −17.0 | −8.3 / −12.9 | essential |
| Linear head instead of MLP | −1.7 / −6.9 | −1.6 / −4.3 | −2.1 / −7.9 | −1.6 / −4.4 | needed |
| No deviation-from-group readout | −0.9 / −3.6 | −0.9 / −1.9 | −1.1 / −4.5 | −0.8 / −1.9 | helps |
| + 2-hop and kNN hyperedges | −2.9 / −8.0 | −1.8 / −4.0 | −3.1 / −8.1 | −1.8 / −4.0 | **hurts** |
| Admittance-weighted stars | 0.0 / +0.2 | 0.0 / +0.1 | 0.0 / +0.4 | 0.0 / +0.1 | no effect |

## Reading

1. A static HGNN on 1-hop stars is a strong detector (well above GCN, CNN and the location prior)
   but stays a little behind the gated GNN (GGNN), mostly in precision at the top of the ranking.
2. What makes it work is keeping each bus's own state (residual, nonlinear head, deviation
   readout). This is consistent with attacks being *local inconsistencies* that smoothing erases.
3. **Non-local hyperedges hurt on this data.** Adding 2-hop and feature-space kNN hyperedges, the
   motivation for hypergraphs (advisor's slide 3, drawback 1), lowered every metric in every
   scenario. Likely reasons: (a) Li-style attacks are local by construction (≤ 2 hops) and the grid
   has only 14 buses, so there's little non-local structure to find; (b) static HGNN weights all
   hyperedges equally, so irrelevant groups dilute relevant ones. Point (b) is exactly what DHGNN's
   hyperedge attention (β in the advisor's slide 6) and the learned affinity (slide 5) address:
   they let the model *down-weight* unhelpful hyperedges. That is the test for Phase 4–5.
4. Caveat: 14 buses is a small graph for testing non-local structure. The same comparison on a
   118-bus dataset with detectable attacks is needed before drawing a thesis-level conclusion.
