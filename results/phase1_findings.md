# Phase 1 findings: is the 118-bus attack detectable? (2026-11-29)

Dataset `fdia_dataset_ieee118.npz` (professor's generator: random 0.005–0.02 pu P/Q perturbations,
Student-t sensor noise on all of V, θ, P, Q). Plan: `docs/HYPERGRAPH_PLAN.md`, Phase 1.

## Summary

| Detector | Uses measurements? | ROC-AUC random | ROC-AUC topology | PR-AUC random |
|---|---|---|---|---|
| Random guessing | no | 0.500 | 0.500 | ~0.011 |
| Physics reference (AC state estimation + BDD, true network incl. transformers) | yes, no labels | 0.549 | — | 0.012 |
| **Location prior** (bus's attack frequency in training) | **no** | **0.643** | **0.623** | 0.018 |
| Best learned model, per-bus scaling (3 seeds) | yes | 0.604 (GGNN+GAT) | 0.605 (GGNN+GAT) | 0.029 (GGNN) |

1. **The attacks are not detectable from the measurements at this size.** The physics detector,
   which knows the exact network, is near chance (0.549). Snapshot-level bad-data detection flags
   attacked and clean snapshots at the same rate (21.3% vs 21.1% at 95%). Its positive control
   (`physics_strength_sweep.md`) shows it works: ROC-AUC 0.67 at 0.05 pu, 0.87 at 0.2 pu, 0.93 at 1 pu.
   The generator's maximum (0.02 pu) gives 0.53.
2. **Why:** every bus also reports its voltage angle with the same noise as P, so state estimation
   explains an injected P change as a small angle shift (< noise). See
   `tests/test_physics.py::test_angle_measurements_hide_injection_attacks`.
3. **The learned models mostly learn where attacks happen.** A measurement-free prior beats every
   model on ROC-AUC. The gated GNNs are only modestly above it on PR-AUC (0.027–0.029 vs 0.018).
   The location prior must be reported next to every 118-bus result from now on.
4. **Evaluation fixes changed the operating point, not the ranking.** With the validation-tuned
   threshold, the snapshot false-alarm rate fell from 1.00 (every clean snapshot alarmed, October
   tables) to 0.28–0.74, and FAR from 0.29–0.57 to ~0.01. F1 is still ≤ 0.07 for every model.

Full tables: `baselines_random_perbus.md`, `baselines_topology_perbus.md`,
`physics_baseline_random.md`, `physics_strength_sweep.md`.

## Data facts verified against pandapower

- case118 = 173 lines + 13 transformers. The generator's adjacency omits all 13 transformers, so
  buses 67, 80, 86, 115 are isolated in every snapshot.
- 7 parallel-line pairs are merged into one edge (the last line's admittance overwrites the first).
- `res_bus` P/Q include shunt consumption (Q error 0.40 pu if the shunts are double-counted).

## Consequence for the plan

The DHGNN/HGNN comparison cannot be decided on this dataset as generated: the best a perfect
physics model can do is ~0.55 ROC-AUC. To compare models meaningfully, use the Li et al. 14-bus
sets, plus a 118-bus set with either larger attacks (≥ 0.1 pu, where the physics detector reaches
0.79+) or stealthy `a = Hc` attacks (README open question 1). Decision needed from the advisor.
