# IEEE 118-bus dataset candidates: outcomes (2026-11-29)

Two replacements for the original 118-bus dataset, whose attacks turned out to be undetectable
(`phase1_findings.md`). Both are committed; how each was made is in `data/README.md`.

| | Original | **Candidate A** | **Candidate B** |
|---|---|---|---|
| File | `fdia_dataset_ieee118.npz` | `fdia118_attack020.npz` | `li2023_case118_multi_topo.npz` |
| Attack model | Professor's: random ± on P/Q at a load bus + neighbours | Same, magnitude up to **0.2 pu** (was 0.02) | **Stealthy `a = Hc`** (Li et al. 2023), 2 targets, 20% strength |
| Passes bad-data detection? | Yes, but only because it's buried in noise | No (BDD flags 49% of attacked vs 21% of clean snapshots) | **Yes, by construction** (residual change ≤ 1e-11) |
| Graph | Lines only; transformers missing | Same | **Lines + transformers** |
| Topology changes | 40% of samples, 1–4 lines | Same | 10% of samples, 1 branch |
| Samples | 3,000 | 3,000 | 5,600 |

## Results

Test set, per-bus scaling, mean over 3 seeds (± std in the full tables:
`cand_a_random.md`, `cand_a_topology.md`, `cand_b_random.md`). ROC-AUC / PR-AUC. Best learned model in bold.

| Model | Original (random split) | A: random split | A: unseen topologies | B: random split |
|---|---|---|---|---|
| Physics detector (exact grid model, no training) | 0.549 / 0.012 | 0.859 / 0.086 | — | n/a¹ |
| Location prior (no measurements) | 0.643 / 0.018 | 0.643 / 0.018 | 0.624 / 0.017 | 0.714 / 0.068 |
| MLP (no topology) | 0.574 / 0.019 | 0.811 / 0.293 | 0.800 / 0.230 | 0.753 / 0.238 |
| GCN | 0.595 / 0.016 | 0.867 / 0.309 | 0.870 / 0.259 | 0.762 / 0.142 |
| GGNN | 0.595 / 0.029 | 0.872 / 0.366 | 0.875 / 0.347 | **0.971** / 0.775 |
| GGNN + GAT | 0.604 / 0.027 | 0.887 / 0.289 | 0.892 / 0.279 | 0.970 / **0.783** |
| HGNN | — | **0.906 / 0.429** | **0.904 / 0.421** | 0.946 / 0.630 |

¹ The physics detector is an AC estimator; candidate B's attacked quantities follow the DC model,
so it does not apply. B's attacks are stealthy against DC bad-data detection by construction.

Top-1 localization (attacked snapshots where the highest-scored bus is truly attacked):
A random: HGNN 0.59, GGNN 0.57, MLP 0.57; B: GGNN 0.98, HGNN 0.95, MLP 0.87.

## What this shows

1. **Both candidates fix the core problem.** Every learned model is now far above the
   measurement-free location prior, on both datasets. On the original dataset none of them was.
2. **Candidate A:**
   - HGNN is the best model on both splits (ROC-AUC 0.906, PR-AUC 0.43 vs 0.37 for GGNN).
   - Results on unseen topologies match the random split, so the models generalize to grid
     configurations they never trained on.
   - The learned models also beat the physics detector, mostly on PR-AUC (0.43 vs 0.09), so they
     use more than the per-bus physics residual.
3. **Candidate B:**
   - This is the harder threat model: attacks built to pass bad-data detection.
   - The gated GNNs are clearly best (ROC-AUC 0.97, PR-AUC 0.78), with HGNN behind (0.946 / 0.63).
     This is the same ranking as on the Li 14-bus data (`hgnn_li2023_summary.md`).
   - Models that ignore topology or just average neighbours (MLP, GCN) barely beat the location prior.
4. **The two candidates answer different research questions.**
   - A: can a detector find *non-stealthy* injections that are near the noise floor, using the topology?
   - B: can it find attacks *designed to pass bad-data detection*?
   - B is closer to the FDIA literature (Liu et al. 2011; Li et al. 2023) and has a complete grid
     model. A keeps the professor's attack design.

## Candidate B40: stealthy attacks on unseen topologies

B40 = candidate B with 40% of samples having one branch out (B has 10%), so the unseen-topology
split has a test set (825 snapshots, all on topologies absent from training). 3 seeds.
ROC-AUC / PR-AUC (full tables: `cand_b40_random.md`, `cand_b40_topology.md`):

| Model | B: random split | B40: random split | **B40: unseen topologies** |
|---|---|---|---|
| Location prior | 0.714 / 0.068 | 0.721 / 0.073 | 0.716 / 0.069 |
| MLP | 0.753 / 0.238 | 0.736 / 0.214 | 0.724 / 0.207 |
| GCN | 0.762 / 0.142 | 0.748 / 0.135 | 0.723 / 0.131 |
| GGNN | **0.971** / 0.775 | 0.969 / 0.752 | 0.948 / **0.669** |
| GGNN + GAT | 0.970 / **0.783** | **0.971 / 0.769** | **0.950** / 0.654 |
| HGNN | 0.946 / 0.630 | 0.939 / 0.597 | 0.921 / 0.527 |

- **More topology changes matter little when test layouts were also seen in training** (B vs B40,
  random split: ROC-AUC within 2 points; PR-AUC 0.7–3.3 points lower, most for HGNN).
- **Unseen layouts are clearly harder for stealthy attacks:** GGNN loses 2.1 ROC-AUC and 8.3 PR-AUC
  points, HGNN 1.8 / 7.0. On candidate A, unseen layouts cost almost nothing. A stealthy attack is
  built from the grid's own measurement model (`a = Hc`), so a detector partly has to learn what
  "consistent with this topology" looks like, which transfers imperfectly to a new topology.
- Ranking is unchanged: gated GNNs first, HGNN second, topology-blind and averaging models near the
  location prior. This is the most demanding test in the project so far, and the natural one for
  DHGNN and the affinity model on 118-bus.

Provenance: the B40 random-split run reports `git_dirty: true` (it ran while the affinity model was
uncommitted; none of the six models evaluated here uses that code). The unseen-topology run is clean (`95532ae`).

## Caveats

- 3 seeds. Seed 0 was not used to tune anything on these datasets. HGNN's design was chosen on
  Li 14-bus seed 0.
- B has no unseen-topology split. Only 10% of its samples change topology (as in Li et al.),
  which leaves that split with an empty test set. **Candidate B40** (`li2023_case118_multi_topo40.npz`,
  40% topology changes, made with `--topo-frac 0.4`) fixes this: 825 test snapshots on unseen
  topologies. Results in the section above.
- DHGNN and the advisor's affinity model are not in these tables yet (evaluated on Li 14-bus so far:
  `dhgnn_li2023_summary.md`, `affinity_li2023_summary.md`). Next step once a dataset is chosen.
