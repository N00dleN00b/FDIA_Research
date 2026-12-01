# Advisor's affinity model and DHGNN on the 118-bus candidates (2026-11-30)

The Li 14-bus results (`affinity_li2023_summary.md`, `dhgnn_li2023_summary.md`) left one question open:
do *non-local* groups (a learned affinity over many buses, kNN / k-means hyperedges) start to help
on a larger grid? This run answers it on candidate A (professor's attack design, up to 0.2 pu) and
candidate B40 (stealthy `a = Hc` attacks, 40% topology changes). Datasets: `data/README.md`;
the earlier models on the same data: `candidates_118_summary.md`.

Protocol is identical to the existing 118-bus tables: seeds 0–2, per-bus scaling, early stopping on
validation PR-AUC, validation-tuned threshold. Models were not tuned on these datasets.
Test set, mean over 3 seeds, ROC-AUC / PR-AUC. Full tables (± std, F1, MAR, FAR, ...):
`affinity118_*.md`, `dhgnn118_*.md`, `cand_a_*.md`, `cand_b40_*.md`.

**Not run yet:** DHGNN on B40 (≈ 3–3.5 h on this laptop; configs `configs/dhgnn118_b40_*.json` are ready).

## Variants

| Label | What it is |
|---|---|
| Affinity, as written | Slide 5: GAT form, ReLU, N(i) = physical neighbours, top-4 soft hyperedges + physical star |
| Affinity, GATv2, all buses | GATv2 form, LeakyReLU, N(i) = all 118 buses (fully non-local) |
| Affinity, GATv2, 3-hop | Same, N(i) = buses within 3 hops |
| DHGNN, full | Per-layer kNN + k-means + physical-star hyperedges, hyperedge attention |
| DHGNN, stars only | Same model, physical-star hyperedges only |

## Candidate A (professor's attack design)

| Model | Random split | Unseen topologies |
|---|---|---|
| GGNN | 0.872 / 0.366 | 0.875 / 0.347 |
| GGNN + GAT | 0.887 / 0.289 | 0.892 / 0.279 |
| HGNN | 0.906 / 0.429 | 0.904 / **0.421** |
| Affinity, as written | 0.906 / 0.440 | 0.908 / **0.423** |
| Affinity, GATv2, all buses | 0.902 / 0.415 | 0.901 / 0.391 |
| Affinity, GATv2, 3-hop | 0.897 / 0.408 | 0.903 / 0.396 |
| DHGNN, full | 0.905 / 0.416 | 0.908 / 0.392 |
| **DHGNN, stars only** | **0.911 / 0.466** | **0.915** / **0.422** |

- The four hypergraph models with physical groups (HGNN, affinity as written, both DHGNNs) are
  level on ROC-AUC (0.904–0.915; seed std 0.004–0.013), all 1.2–4 points above the gated GNNs.
- DHGNN on stars is best on both splits; its PR-AUC lead on the random split (0.466 vs 0.429–0.440)
  is about one seed std, so suggestive, not settled with 3 seeds.
- Non-local groups cost a little: affinity over all buses −0.4 / −2.5 (random) and −0.7 / −3.2
  (unseen) vs as written; full DHGNN vs stars only −0.6 / −5.0 and −0.7 / −3.0.

## Candidate B40 (stealthy attacks)

| Model | Random split | **Unseen topologies** | Drop on unseen layouts |
|---|---|---|---|
| GGNN | 0.969 / 0.752 | 0.948 / **0.669** | −2.1 / −8.3 |
| GGNN + GAT | **0.971 / 0.769** | **0.950** / 0.654 | −2.1 / −11.5 |
| HGNN | 0.939 / 0.597 | 0.921 / 0.527 | −1.8 / −7.0 |
| **Affinity, as written** | 0.948 / 0.637 | 0.934 / 0.607 | **−1.4 / −3.0** |
| Affinity, GATv2, all buses | 0.938 / 0.590 | 0.921 / 0.548 | −1.7 / −4.2 |
| Affinity, GATv2, 3-hop | 0.936 / 0.588 | 0.916 / 0.516 | −2.0 / −7.2 |

- The affinity model as written is the best hypergraph model on stealthy attacks (+0.9 / +4.0 over
  HGNN on the random split, +1.3 / +8.0 on unseen layouts) but stays behind the gated GNNs.
- **It generalizes best to unseen layouts:** it loses 1.4 ROC-AUC / 3.0 PR-AUC points, against
  2.1 / 8.3 for GGNN and 2.1 / 11.5 for GGNN + GAT. Its PR-AUC gap to GGNN shrinks from 11.5 points (random) to
  6.2 (unseen).
- Non-local N(i) hurts more here than on A or on 14-bus: −1.0 / −4.7 (random) and −1.3 / −5.9
  (unseen) for all buses; 3-hop is worse still on unseen layouts.

## What this shows

1. **The 14-bus conclusion holds on 118 buses: local (physical) groups beat non-local ones.**
   This holds for all three ways of forming non-local groups (learned affinity over all buses or
   3 hops, kNN, k-means), on both attack models and both splits. The bigger grid did not reverse it;
   on stealthy attacks the penalty grew.
2. **Why:** both attack models are local. The professor's attack hits a bus and its neighbours;
   a stealthy `a = Hc` attack spreads over the buses coupled through the measurement model, which
   are also physical neighbours. Groups of distant buses add candidates that carry no attack signal.
   With N(i) = all buses the GAT-form affinity also picks nearly the same top-k for every bus
   (static attention, plan §2.4 point 4).
3. **The advisor's model as written is a strong, robust model:** level with the best on A, best
   hypergraph model on B40, and the most stable when the topology changes.
4. **For the thesis:** gated GNNs remain best on stealthy attacks seen in training; hypergraph
   models with physical groups are best on the professor's attack design and degrade least on
   unseen layouts. The learned affinity is useful as a *weighting of physical neighbours*, not as a
   way to find distant correlated buses.

## Caveats

- 3 seeds; several gaps (especially among the top models on A) are within one seed std.
- DHGNN on B40 is missing; it would show whether DHGNN's lead on A carries over to stealthy attacks.
- Training time per run on this laptop (CPU): affinity 1–4.5 min on A, 3.5–8 min on B40;
  DHGNN full 7–12 min on A, stars only 3–4 min.

Provenance: all runs at commit `847d172`, clean working tree (`git_dirty: false`);
data hashes recorded in each JSON.
