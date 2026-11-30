# Test procedure

Run these in order. Each step says what to run, how long it takes, and what "pass" looks like.
All commands run from the project folder with the `.venv` activated.

## Step 1 — Unit tests (15 s)

```
python -m pytest -v
```
**Pass:** 103 passed, 1 deselected (~45 s). Test files: core data/metrics/models/pipeline, `test_batch.py`
(data containers), `test_experiment.py` (runner), `test_hypergraph.py` (hypergraph builders + HGNN), `test_dhgnn.py` (dynamic hyperedges, vertex/edge convolution), `test_affinity.py` (advisor's affinity model), `test_li2023.py` (10, replication), `test_physics.py`
(8, reference detector). These check, without any real data:
- data loading, NaN handling (islanded buses are masked, not scaled as 0), splits partition the data, the topology split never leaks a topology into test
- every model's forward and backward pass, finite outputs, every weight receives a non-zero gradient, and attention only looks at real neighbours
- metrics: tie-aware ROC-AUC, PR-AUC, the validation-tuned threshold, top-1 localization, and the reason we don't trust accuracy alone (all-normal prediction = 99% accuracy, F1 0)
- the AC state estimator (`fdia/physics.py`) reproduces pandapower power flows exactly, follows the chi-square law under noise, and localizes an injected attack
- a tiny end-to-end training run that must learn an obvious attack (ROC-AUC > 0.9)
- graph models are permutation-equivariant (renumbering buses only renumbers outputs) and their receptive field is bounded by their hop count (the advisor's "1-hop" drawback, as a test)
- the experiment runner gives the same numbers as calling `fit()` directly, and results record the git commit and a data hash

**Slow tier (~1 min):** `python -m pytest -m slow` runs the golden regression: fixed data and seed must
reproduce `tests/golden/li2023_single_topo.json` within 0.02. Run it before merging any change to data
handling, training or models. If a change is *meant* to alter results, regenerate with
`FDIA_UPDATE_GOLDEN=1 python -m pytest -m slow` and say why in the commit message.

GitHub Actions (`.github/workflows/tests.yml`) runs the fast tier on every push.

Windows note: the project venv currently lives in WSL (Ubuntu). Run commands from a WSL shell
(`cd /mnt/c/.../FDIA_Research && .venv/bin/python -m pytest`).

## Step 2 — Get data

Small set for fast iteration (~2 min):
```
python scripts/generate_data.py --samples 200 --out data/small.npz
```
Full set (~20–40 min, or use the professor's file):
```
python scripts/generate_data.py --samples 3000 --seed 42
```

## Step 3 — Dataset sanity check (10 s)

```
python scripts/check_dataset.py --data data/fdia_dataset_ieee118.npz
```
Writes `results/dataset_summary.json`.
**Pass:** shape checks say PASS. Two WARNs are **expected** with the current generator and are open questions for
the professor, not bugs in the test bed:
- `no NaN features` → islanded buses after line trips (handled: set to 0 in `fdia/data.py`)
- `no isolated buses` → transformers are not included as edges

Look at: attacked-sample rate (~0.5), attacked-node rate (~0.01), number of unique topologies.

## Step 3b — Physics reference detector (~5 min)

```
python scripts/physics_baseline.py
```
AC weighted-least-squares state estimation + bad-data detection with the true network model.
Writes `results/physics_baseline_random.md`. This is the "can the attack be seen at all?" ceiling:
compare every learned model against it. **Pass:** mean J/dof on clean snapshots ≈ 1 (≈ 1.1 with the
generator's heavy-tailed noise); far above 1 means the network model doesn't match the data.

## Step 4 — Baselines, random split (~10–20 min on CPU)

```
python scripts/run_baselines.py
```
Writes `results/baselines_random.md` and `.json`. Models: MLP (ignores topology), GCN, GGNN, GGNN+GAT.

Defaults (since 2026-11-29): early stopping on validation PR-AUC, decision threshold tuned for F1 on
validation, islanded buses masked. `--legacy` reproduces the October tables exactly
(F1 at logit 0, threshold 0, NaN → 0).

## Step 5 — Baselines, unseen-topology split

```
python scripts/run_baselines.py --split topology
```
This is the experiment that matches the research claim: does using topology help on grid configurations
the model never saw?

## Step 6 — For reportable numbers: multiple seeds

```
python scripts/run_baselines.py --split topology --seeds 0 1 2 3 4
```
Tables then show mean ± std.

## Reading the results table

| Column | Meaning | Good |
|---|---|---|
| F1 | Balance of precision and recall on attacked buses | high |
| ROC-AUC | Ranking quality, threshold-free. 0.5 = random guessing | high |
| PR-AUC | Precision-recall area, threshold-free. Random = positive rate (~0.01 on 118-bus), not 0.5 | high |
| Top-1 loc. | Of attacked snapshots, fraction where the top-scored bus is truly attacked | high |
| Precision | Of buses flagged, fraction truly attacked | high |
| Recall | Of attacked buses, fraction caught | high |
| MAR | Missed-alarm rate = 1 − recall (Li et al. report this) | low |
| FAR | False-alarm rate on normal buses | low |
| Node acc | Per-bus accuracy — **misleading on its own** | — |
| Snapshot detect / false alarm | "Was this snapshot attacked at all?" | high / low |

## After each experiment

```
git add results/
git commit -m "Results: <what you ran>"
git push
```
