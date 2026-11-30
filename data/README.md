# Data

All datasets below **are committed**, so `git pull` gets them. Each one can also be regenerated
exactly (same seed = same file). Scratch files like `small.npz` are git-ignored.

## IEEE 118-bus

| File | Attacks | Graph | How to make it | Notes |
|---|---|---|---|---|
| `fdia_dataset_ieee118.npz` | Professor's generator: random ±0.005–0.02 pu on P (and half on Q) at a load bus + random neighbours. Not stealthy | Lines only (transformers missing); 40% of samples have 1–4 lines tripped | `python scripts/generate_data.py --samples 3000 --seed 42` | Original dataset. **Attacks are hidden by noise**: even the physics detector with the exact network gets ROC-AUC 0.55 (`results/phase1_findings.md`) |
| `fdia118_attack020.npz` | **Candidate A.** Same generator, attack size ±0.005–**0.2** pu (only `max_attack_power` changed) | Same as above | `python scripts/generate_data.py --samples 3000 --seed 42 --max-attack 0.2 --out data/fdia118_attack020.npz` | Minimal change to the professor's design. Detectable: physics detector ROC-AUC 0.86 (`results/physics_baseline_cand_a.md`). Attacks are still not stealthy (bad-data detection flags 49% of attacked vs 21% of clean snapshots) |
| `li2023_case118_multi_topo.npz` | **Candidate B.** Stealthy `a = Hc` attacks (Li et al. 2023 model) on two load buses, 20% strength; spreads to 1st/2nd-order neighbours through zero-injection buses | **Lines + transformers**, parallel lines summed; 10% of samples with one branch out (grid kept connected) | `python scripts/generate_li2023_data.py --case case118 --scenario multi_topo --samples 5600 --seed 42 --out data/li2023_case118_multi_topo.npz` | DC state-estimation model. **Invisible to bad-data detection by construction** (residual change ≤ 1e-11, checked on every sample). 5,600 samples, ~8 labelled buses per attacked sample |
| `li2023_case118_multi_topo40.npz` | **Candidate B40.** Same as B | Same as B, but **40%** of samples with one branch out (the original dataset's rate) | `python scripts/generate_li2023_data.py --case case118 --scenario multi_topo --topo-frac 0.4 --samples 5600 --seed 42 --out data/li2023_case118_multi_topo40.npz` | Makes an unseen-topology test possible for B: 825 test snapshots on topologies never seen in training (B itself leaves that test set empty). Stealth check passed |
| `small.npz` (ignored) | Professor's generator | | `python scripts/generate_data.py --samples 200 --out data/small.npz` | Quick tests, ~2 min |

**Choosing between A and B** (decision pending with the advisor): A keeps the professor's attack
model and grid and only makes attacks large enough to see. B is the harder, more realistic threat
(attacks designed to pass bad-data detection) on a complete grid model, but uses the DC
approximation for the attacked quantities. Results for both: `results/candidates_118_summary.md`.

## IEEE 14-bus (Li et al. 2023 replication)

`li2023_{single,multi,single_topo,multi_topo}.npz` (paper Tables 2–5) and `li2023_single_sNN.npz`
(attack strength NN%, Fig. 13). Made by `scripts/replicate_li2023.py` / `scripts/generate_li2023_data.py`;
see `docs/REPLICATION_LI2023.md`.

## File contents

- `x` (S, N, 4): per bus `[V (pu), theta (rad), P (pu), Q (pu)]`
- `a` (S, N, N): adjacency weighted by branch admittance 1/|z|; 0 = no in-service branch
- `y` (S, N): 1 = this bus's measurements were falsified, 0 = normal
- Li-style files also have `bdd_J_clean`, `bdd_J_attacked` (bad-data residual before/after the
  attack; identical = stealthy), `attacked`, `topology_changed` (per-sample flags)

Generators: `data_generation/data_generation.py` (professor's original, unmodified;
`scripts/generate_data.py` only adds a fixed seed, parallel workers and `--max-attack`) and
`src/fdia/li2023.py` (Li et al. model).
