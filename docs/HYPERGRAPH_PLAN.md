# Plan: from pairwise GNNs to dynamic hypergraph FDIA detection

Status: proposal, 2026-11-29. Covers (1) a review of the current pipeline, (2) the hypergraph modelling plan
(HGNN, DHGNN and the advisor's learned-affinity variant), (3) the testing plan, and (4) the order of work.

---

## 0. Where the project stands

- **Task:** per-bus FDIA detection and localisation. Each snapshot is a graph with nodes = buses,
  features `x (N, 4) = [V, θ, P, Q]`, admittance-weighted adjacency `a (N, N)`, labels `y (N,)`.
  Inductive setting: thousands of small graphs (N = 14 or 118), not one large graph.
- **Datasets:** professor's AC 118-bus set (3,000 samples, random 0.5–2% P/Q perturbations, 40% with
  1–4 line trips); Li et al.-style DC 14-bus sets (stealthy `a = Hc`, 5,600 samples per scenario).
- **Models:** MLP, CNN, GCN (Kipf), GGNN, GGNN+GAT (Li et al. 2023). All take `(x, a_hat)` and return
  per-bus logits.
- **Results:** gated GNNs replicate Li et al. within 0–4 points on 14-bus. On the 118-bus set every
  model is near chance (ROC-AUC 0.56–0.59).

### What the advisor's notes add (slides 1–6)

| Slide | Point | What it means for the code |
|---|---|---|
| 1 | Grid = graph; adjacency (edges) + per-node feature matrix → attack classification | Already how the data is laid out |
| 2 | Kipf GCN: X, A → stacked graph filters → detection | `GCN` in `models.py` |
| 3 | **Drawback 1:** edges are pairwise only, so correlation between buses that are *not* directly connected is missed. **Drawback 2:** a layer sees only the 1-hop neighbourhood | Motivates hyperedges (groups of any size, not only physical neighbours) and a receptive-field test (§3.3) |
| 4 | DHGNN step 1: *dynamic* hyperedge construction, recomputed at every layer; a hyperedge is a group (cluster) of nodes | §2.3 |
| 5 | Learned pairwise affinity per layer: $S^l_{ij} = \dfrac{\exp(\mathrm{ReLU}(a^\top[W_1 h_i^{l} \Vert W_2 h_j^{l}]))}{\sum_{k\in N(i)} \exp(\mathrm{ReLU}(a^\top[W_1 h_i^{l} \Vert W_2 h_k^{l}]))}$ | §2.4: the affinity decides which buses share a hyperedge |
| 6 | GCN uses node-to-node $A_{ij}$; the new model uses node-to-hyperedge. Update: $\tilde h_v^{(l+1)} = \sigma\big(\sum_{e\in E} \beta^l_{ev}\, Q^l z^l_e\big)$ | $z_e$ = hyperedge embedding (vertex convolution), $\beta_{ev}$ = attention of node $v$ over its hyperedges (hyperedge convolution), $Q^l$ = learnable transform. This is DHGNN's two-stage convolution |

---

## 1. Review: technical debt and areas of concern

Ranked by how much each one can mislead a thesis result.

### 1.1 Data and labels (highest impact)

1. **The 118-bus attacks are probably below what any model can detect.** The generator adds Student-t
   noise (df = 4, scale 0.004) to *every* feature, so the noise std is ≈ 0.0057 pu. The attack is
   0.005–0.02 pu on P, i.e. about 1–3.5 noise standard deviations, at buses whose P varies by tenths of a
   pu between samples (±40% load scaling, ±20% per-load noise). The only signal left is the
   inconsistency between attacked P and the (unchanged) V, θ of the bus and its neighbours. But θ noise of
   0.004 rad times a line susceptance of 10–100 pu means the power flow implied by θ is uncertain by
   about 0.04–0.4 pu, which is larger than the attack. *This is an estimate. Verify it with the detectability-ceiling experiment
   in Phase 1 before building anything bigger.* If it holds, no hypergraph model will move the 118-bus numbers, and
   the thesis needs a dataset where a detector can win.
2. **The 118-bus attacks are not stealthy.** The docstring says "2% stealthy perturbation", but it is a random
   ±m on P (and ±m/2 on Q, same sign) with V and θ untouched. It is not `a = Hc`, and nothing checks it
   against bad-data detection. (README open question 1.)
3. **Graph is missing branches.** The generator only loops over `net.line`, so transformers are not edges
   (up to 6 isolated buses per sample, `results/dataset_summary.json`). Also `adj[f,t] = y` overwrites
   parallel lines instead of adding them: MATPOWER case118 has 186 branches, but the intact graph has at
   most 166 edges. Admittances are in 1/Ω across voltage levels, not per-unit.
4. **Islanded buses become out-of-distribution values.** `clean()` sets NaN V/θ to 0. After per-bus
   scaling, V = 0 is a z-score of about −30, and the zeros also distort that bus's mean/std. There's no mask
   feature, and attacked islanded buses keep label 1.
5. **No metadata is saved.** The `.npz` has only `x, a, y`. Without the clean measurements, the attack vector,
   magnitude, centre bus, tripped lines, topology id, load scale and BDD residual, we can't stratify results
   (detection vs magnitude, vs distance to a tripped line) or write stealthiness tests for the 118-bus data.
6. **Dense per-sample adjacency.** 3,000 × 118 × 118 float32 ≈ 167 MB in memory for only 987 unique
   topologies. That's fine now, but 10× more samples or case300 runs out of laptop RAM. Store a
   topology table plus a per-sample topology id.

### 1.2 Evaluation

7. **The decision threshold is never tuned.** `node_metrics` thresholds logits at 0 after training with
   `pos_weight ≈ 93`, so models flag many buses. In `baselines_topology.md`, **snapshot false-alarm
   rate = 1.000 for every model**: every clean snapshot raises an alarm. Choose the threshold on
   validation data (max F1, or a fixed FAR budget) and add **PR-AUC**, which suits 1% positives better
   than ROC-AUC.
8. **`roc_auc` doesn't handle ties.** It uses ordinal ranks from `argsort`, so constant or saturated
   scores give an arbitrary AUC. Use average ranks (`scipy.stats.rankdata`).
9. **The unseen-topology split is confounded.** The intact grid (~60% of samples) is always in train, so
   val/test contain *only* contingency snapshots. A drop from random to topology split mixes up "unseen
   topology" with "any line tripped". Also report results on the contingency samples of the random split.
10. **Single seed, no uncertainty.** README tables are seed 0. The replication doc already notes 5-point
    swings at weak attacks. Thesis numbers need ≥ 5 seeds, mean ± std, and paired comparisons.
11. **No "unseen attack location" split.** With per-bus scaling the models may memorise which buses get
    attacked. A split that holds out attack *centres* tests whether they generalise.

### 1.3 Code structure

12. **The model interface is fixed at `forward(x, a_hat)`.** `prepare()` passes only the
    *Kipf-normalised* adjacency. Hypergraph models need the raw topology (to build star hyperedges) and
    a node mask, so this has to change before adding any hypergraph model (see §2.5).
13. **Not an installable package.** `pyproject.toml` only has pytest settings. Every script uses
    `sys.path.insert`. Add a `[project]` section and `pip install -e .`.
14. **Experiment scripts duplicate each other.** `run_baselines.py`, `attack_strength_sweep.py` and
    `replicate_li2023.py` each re-implement looping, aggregation and Markdown output. Merge them into one
    config-driven runner before ablations add 10+ more variants.
15. **Reproducibility gaps.** `set_seed` doesn't seed Python's `random`, and torch determinism flags are not set.
    Results JSON stores the config but not the git commit or dataset hash.
16. **No CI and no test tiers.** All tests run every time. There are no `slow` or `pandapower` markers.
17. **Small bugs and stale docs.**
    - `li2023.generate`: if 20 random branch picks all island the grid, `oos` stays `()` and `oos[0]`
      raises `IndexError`. This is rare on 14-bus and likelier on 118-bus.
    - `.vscode/settings.json` points at `.venv/bin/python` (Linux path). On Windows it is
      `.venv\Scripts\python.exe`.
    - `SETUP.md` says "13 passed", while README and TEST_PROCEDURE say 24.
    - `generate_data.py` docstring repeats the `--merge-from` line.
18. **Environment:** this machine currently has no Python interpreter on PATH. Fix this first (Phase 0).

### 1.4 A modelling risk that carries over to hypergraphs

The replication found GCN far weaker than GGNN (77% vs 96%), probably because symmetric-normalised
averaging *smooths away* the one attacked bus. HGNN's operator $D_v^{-1/2} H W D_e^{-1} H^\top D_v^{-1/2}$
is an even stronger low-pass filter (one layer with star hyperedges already mixes 2 hops). FDIA
detection looks for a *local inconsistency*, which is a high-frequency signal. So every hypergraph model below
keeps the bus's own features (residual or concatenation) and also feeds the **deviation from hyperedge
consensus** $h_v - z_e$. An attacked bus is exactly the member that disagrees with its group.

---

## 2. Graph and hypergraph modelling plan

### 2.1 Why hyperedges fit this problem physically

| Hyperedge source | Members | Physical reason |
|---|---|---|
| **1-hop star** $e_v = \{v\} \cup N_1(v)$ | bus + neighbours | KCL: $P_v$ depends on $V, \theta$ of exactly this group. It is also the professor's attack footprint (centre + subset of neighbours) |
| **2-hop star** $\{v\} \cup N_1 \cup N_2$ | | Footprint of a stealthy `a = Hc` attack (Li et al. §2.8, zero-injection spreading) |
| **Feature-space kNN** | $v$ + its $k$ nearest buses in embedding space | Advisor drawback 1: correlated but non-adjacent buses (similar load profiles, and attacked buses that are all outliers) |
| **k-means cluster** | buses in the same cluster | Global grouping (DHGNN's global context) |
| **Learned affinity top-k** | $v$ + top-$k$ of $S^l_{v\cdot}$ | Advisor slide 5: the model learns which buses belong together |

### 2.2 HGNN (Feng et al., AAAI 2019): static hypergraph baseline

Per snapshot, dense and batched: $H \in \{0,1\}^{B\times N\times E}$, hyperedge weights $w \in \mathbb{R}_{\ge 0}^{E}$,
$d(v) = \sum_e w_e H_{ve}$, $\delta(e) = \sum_v H_{ve}$.

$$X^{(l+1)} = \sigma\!\left(D_v^{-1/2} H W D_e^{-1} H^\top D_v^{-1/2} X^{(l)} \Theta^{(l)}\right)$$

This is the $K=1$ truncated Chebyshev approximation of spectral hypergraph convolution, with the
hypergraph Laplacian $\Delta = I - D_v^{-1/2} H W D_e^{-1} H^\top D_v^{-1/2}$.

- **Hypergraph:** multi-modal concatenation $H = [H_{\text{star1}} \mid H_{\text{star2}} \mid H_{\text{kNN}(x)}]$,
  as in the paper. Each topology's star hyperedges are computed once and cached by topology id.
- **Isolated buses:** every bus always gets its own singleton hyperedge $\{v\}$, so $d(v) > 0$ and there are no
  NaN/Inf values.
- **Weights:** $w_e = 1$ to start. Ablation: $w_e$ = mean log-admittance inside the star.
- **Readout:** `Linear([h_v ‖ x_v ‖ h_v − mean_{e∋v} z_e]) → logit`.
- **Exit criterion:** on Li 14-bus (single, single_topo), HGNN beats our GCN and is no worse than
  GGNN − 2 points (5 seeds).

### 2.3 DHGNN (Jiang et al., IJCAI 2019): dynamic hypergraph

Each layer $l$, **per snapshot** (never across the batch):

1. **Dynamic hypergraph construction** on the current embeddings $h^{(l)}$:
   - local: $e^{\text{knn}}_v = \{v\} \cup \mathrm{kNN}_k(v)$ (Euclidean, $k \in \{4, 8, 16\}$);
   - global: batched k-means with $C$ clusters and a fixed number of Lloyd iterations. Each $v$ joins the
     hyperedges of its $S$ nearest clusters, with members sampled to a fixed size $k$;
   - plus the static physical stars from §2.2, so the model never loses the topology.
   - Construction runs under `torch.no_grad()`. Gradients flow through the features, not the selection.
2. **Vertex convolution** (one per hyperedge, members $X_e \in \mathbb{R}^{k\times d}$, sorted by distance to the
   centroid, ties broken by bus index): $T = \mathrm{MLP}(X_e) \in \mathbb{R}^{k\times k}$, $X_e' = T X_e$, then
   a 1-D convolution over the $k$ members → $z_e \in \mathbb{R}^{d}$.
3. **Hyperedge convolution** (advisor slide 6): for each $v$ and its adjacent hyperedges
   $\mathrm{adj}(v)$, $\beta_{ev} = \mathrm{softmax}_{e\in \mathrm{adj}(v)}\big(\mathrm{MLP}(z_e)\big)$ and
   $\tilde h_v^{(l+1)} = \sigma\big(\sum_{e\in \mathrm{adj}(v)} \beta_{ev}\, Q^l z_e\big)$, then the residual and
   deviation readout from §1.4.

Cost for N = 118: kNN is one $N\times N$ distance matrix per snapshot. k-means with $C \le 16$ and 10
iterations is negligible next to GGNN's 3 GRU steps. Log time per epoch anyway (§3.6).

### 2.4 Advisor's learned-affinity variant (slide 5)

Replace Euclidean kNN with the learned affinity $S^l$, and form $e_v = \{v\} \cup \mathrm{top}\text{-}k_j\, S^l_{vj}$.
Three design points to agree on with the advisor:

1. **Gradient path.** If $S^l$ is used only to *pick* the top-k members, then $a, W_1, W_2$ receive **no
   gradient** and never learn. Use $S^l_{vj}$ as soft member weights inside the vertex convolution (or as
   $H_{ve}$ values). The test "every parameter gets a non-zero gradient" (§3.3) catches this.
2. **Neighbour set $N(i)$.** If $N(i)$ is the physical neighbourhood, hyperedges stay local and drawback 1
   (non-adjacent correlation) is not addressed. Proposal: take the softmax over all buses (cheap at N = 118)
   or over the 3-hop neighbourhood, and compare both.
3. **ReLU vs LeakyReLU.** With ReLU every negative score becomes $\exp(0) = 1$: these candidates tie
   and pass zero gradient. GAT uses LeakyReLU(0.2). Proposal: LeakyReLU, with ReLU as an ablation.
4. **Static attention (found while implementing, 2026-11-29).** $a^\top[W_1 h_i \Vert W_2 h_j] = u_i + v_j$
   with $u_i = a_1^\top W_1 h_i$, $v_j = a_2^\top W_2 h_j$. ReLU/LeakyReLU and softmax are monotone, so for a
   fixed $i$ the ranking of candidates $j$ depends on $v_j$ only. With $N(i)$ = all buses, **every bus picks
   the same top-k members** (the global top-k by $v_j$, skipping itself): at most $k+1$ distinct hyperedges
   in the whole grid. This is GAT's known "static attention" limitation (Brody et al., ICLR 2022). With
   $N(i)$ = physical neighbours it is harmless but the hyperedges stay local (point 2). Fix: the GATv2 form
   $a^\top \mathrm{LeakyReLU}(W_1 h_i + W_2 h_j)$, whose rankings differ per bus. Both are implemented
   (`src/fdia/affinity.py`, `form="gat" | "gatv2"`); `tests/test_affinity.py` proves the identity exactly.

### 2.5 Code changes

```
src/fdia/
├── batch.py            # GraphBatch dataclass: x, a_raw, a_hat, node_mask, topo_id, meta
├── hypergraph.py       # pure builders: star_hyperedges(a, hops), knn_hyperedges(h, k),
│                       #   kmeans_hyperedges(h, C, iters, seed), affinity_topk(S, k),
│                       #   hgnn_operator(H, w), incidence_stats(H)
├── layers/
│   ├── hgnn_conv.py    # HGNNConv (dense, batched)
│   ├── dhg_conv.py     # VertexConv (T + Conv1d), EdgeConv (MLP attention β)
│   └── affinity.py     # advisor's S^l
├── models.py           # + HGNN, DHGNN, AffinityDHGNN; all take forward(batch)
├── data.py             # topology table + ids, islanded-bus mask, new splits
├── metrics.py          # + PR-AUC, tie-aware AUC, val-tuned threshold, top-k localisation
└── experiment.py       # single config-driven runner (replaces the 3 near-duplicate scripts)
```

- Migrate the old models with a thin adapter (`forward(batch) → old_forward(batch.x, batch.a_hat)`), so
  results from before the refactor reproduce exactly. A regression test checks this (§3.5).
- Keep everything dense: N ≤ 300 makes dense batched tensors faster and simpler than PyG or DGL sparse
  ops, with no new heavy dependency. Use the `dhg` library (DeepHypergraph, by the HGNN/DHGNN authors)
  only as an *optional test oracle* for HGNNConv.
- Leave the professor's generator unmodified and add `src/fdia/gen118.py` (v2), behind advisor approval
  of README open questions 1–3. v2 includes transformers, sums parallel lines, uses per-unit admittances,
  offers an optional stealthy AC/DC attack mode, saves the metadata listed in §1.1.5, and masks or drops islanded buses.

### 2.6 Figures for the thesis

| Figure | Content |
|---|---|
| Hyperedge overlay | 118-bus one-line layout with one snapshot's hyperedges drawn as shaded regions, attacked buses highlighted: static stars vs layer-1 vs layer-2 dynamic hyperedges |
| Affinity heatmaps | $S^l$ per layer for a clean vs an attacked snapshot (do attacked buses attract each other?) |
| Hyperedge evolution | Jaccard overlap of each bus's hyperedges between layers, and hyperedge-size and degree histograms |
| Receptive field | Influence of a perturbation at bus $u$ on the output at bus $v$ against hop distance, for GCN / HGNN / DHGNN (shows advisor drawback 2 directly) |
| Detection curves | ROC and PR per model; detection vs attack strength (as in Li Fig. 13) with ±std bands over seeds |
| Generalisation | Metric vs number of tripped lines, and vs hop distance from the attack to the nearest tripped line |
| Per-bus error map | MAR and FAR coloured on the grid layout |
| Ablation bars | §3.6 table as grouped bars with error bars |
| Embeddings | t-SNE/UMAP of node embeddings per layer, coloured by attacked/clean |
| Cost | Training time per epoch and parameters vs model; time vs N (14 → 118 → 300) |

---

## 3. Testing plan

Tiers (pytest markers): **fast** (< 30 s, every commit, CI), **slow** (minutes, before merging a model
change), **experiment** (hours; produce `results/` files, run by hand). Every test below states the claim it
protects.

### 3.1 Data contract and pipeline

| Test | Claim |
|---|---|
| Schema check on every `.npz` (shapes, dtypes, labels ∈ {0,1}, symmetric non-negative `a`) | Everything downstream can rely on the format |
| Islanded buses are masked, never fed as raw 0 into per-bus statistics | Imputed zeros don't distort the scaler |
| Scaler statistics change when train data changes and **don't** change when test data changes | No normalisation leakage |
| Splits partition the indices, for every split mode and seed | No sample lost or duplicated |
| Topology split: no topology id in both train and test. Attack-location split: no centre bus in both | Held-out conditions really are unseen |
| Topology table round-trip: `a == topo_table[topo_id]` | Topology-dedup storage is lossless |
| `GraphBatch` built from the old `prepare()` gives identical `x, a_hat` | The refactor is behaviour-preserving |

### 3.2 Graph and hypergraph construction

| Test | Claim |
|---|---|
| `H.sum(1)` = hyperedge sizes; `(H*w).sum(2)` = $D_v$ diagonal | Degree matrices match the definitions |
| Every bus has degree > 0 (singleton hyperedge), even when fully islanded; operator is finite | No NaN/Inf from $D^{-1/2}$ |
| **2-uniform reduction:** with one hyperedge per graph edge, the HGNN operator equals $\tfrac12(I + D^{-1/2} A D^{-1/2})$ (Feng et al. §3) | The HGNN implementation is correct, checked against a closed form |
| HGNN operator is symmetric, eigenvalues in [0, 1] | Laplacian is well formed |
| 1-hop star of bus $v$ = `{v} ∪ nonzero(a[v])`; 2-hop star matches $(I+A)^2 > 0$ | Physical hyperedges follow the topology |
| kNN hyperedge has exactly $k+1$ members, contains $v$, and its ties are broken deterministically | Construction is well defined |
| k-means is deterministic under a seed; empty clusters are re-seeded; every bus is assigned | No silent degenerate clusters |
| **Batch independence:** constructing hyperedges for a batch gives the same result as one snapshot at a time | kNN and k-means never mix buses from different snapshots |
| Optional: `HGNNConv` output equals `dhg.nn.HGNNConv` for the same $H$, weights and input (skipped if `dhg` is not installed) | Cross-check against the authors' library |

### 3.3 Model forward and backward

Parametrised over **all** models (old and new):

| Test | Claim |
|---|---|
| Output shape `(B, N)`, finite, for random input, islanded buses, and an all-zero row | Robust forward pass |
| `loss.backward()`: **every** parameter gets a finite, not-all-zero gradient | No dead branch (catches the top-k gradient problem in §2.4) |
| **Permutation equivariance:** permuting buses permutes outputs (tolerance 1e-5). The CNN is expected to fail and is marked `xfail` with the reason | Graph models don't depend on bus numbering |
| **Receptive field:** perturbing a bus more than $L$ hops away leaves GCN/GGNN output at $v$ unchanged (exact). For HGNN with star hyperedges the bound is $2L$. For DHGNN, a far-away perturbation *can* change the output | Puts advisor drawbacks 1 and 2 in a test |
| Same seed gives identical outputs and gradients; different seeds differ | Reproducible |
| Overfit one batch of 8 snapshots to loss < 0.05 within 300 steps | The model can learn at all |
| `eval()` vs `train()`: dropout off; output in eval mode is deterministic | Inference is stable |

### 3.4 Attack simulation (physics)

| Test | Claim |
|---|---|
| DC `a = Hc` leaves the WLS residual $J$ unchanged (exists) | Stealthy attacks are stealthy |
| The same-size change made without `Hc` raises $J$ above the χ² threshold (exists) | BDD works, so stealth is meaningful |
| $H$ has full column rank ($N-1$) for the intact grid and every single-outage topology used | Observability: state estimation is well posed |
| KCL: zero-injection buses still read 0 after attack (exists) | Physical consistency |
| Footprint: Li-style labels ⊂ 2-hop of targets (exists); professor-style labels ⊂ {centre} ∪ $N_1$(centre) | Labels match the attack model, and the 1-hop star hyperedges match it too |
| Generator v2: `x_attacked − x_clean` is non-zero exactly where `y = 1` (`label=affected`) | Labels are faithful to what was changed |
| Generator v2: for every BDD threshold (95%, 99%), report and test the fraction of attacks BDD catches; "stealthy" mode must be 0 ± noise | Stealthiness is measured, not assumed |
| Regenerating with the same seed gives a byte-identical file regardless of worker count (exists in spirit; make it a test on 50 samples) | Data is reproducible |
| Topology generator never returns an empty outage list (the `IndexError` path) | Bug in §1.3.17 can't recur |

### 3.5 Integration, controls and regression

| Test | Claim |
|---|---|
| End-to-end on a toy dataset for every model: load → split → fit (2 epochs) → metrics → figures | Pipeline runs |
| **Positive control:** an obvious attack (+3σ) is learned to AUC > 0.9 by every graph model | Training works |
| **Negative control:** with labels shuffled within each snapshot, test AUC ∈ [0.45, 0.55] | No leakage via indices, ordering or scaling |
| **Physics-oracle baseline** (not a test, a reference model): AC/DC power-flow residual $\lvert P_{\text{meas}} - P(V,\theta,Y)\rvert$ as a score | Sets the detectability ceiling (§1.1.1). Learned models are reported relative to it |
| **Golden regression (slow):** Li 14-bus `single`, 1,000 samples, seed 0: each model's metrics within a stored tolerance (e.g. ±1.5 points) | Refactors don't silently change results |
| Pre/post-refactor equality: the old `fit()` and the new runner give identical metrics for MLP/GCN/GGNN on the toy set | Migration is exact |
| Metrics: tie-aware AUC on constant scores = 0.5; PR-AUC of a perfect ranker = 1; the threshold chosen on val is applied to test unchanged | Evaluation is correct |

### 3.6 Experiment matrix (ablations and regression across splits and topologies)

Every row: **5 seeds**, mean ± std, val-tuned threshold, metrics F1 / PR-AUC / ROC-AUC / MAR / FAR / snapshot
FAR / top-k localisation, plus wall-clock time per epoch and to convergence.

| Axis | Values |
|---|---|
| Dataset | Li 14-bus {single, multi, single_topo, multi_topo}, strength sweep {1, 5, 10, 15, 20%}; 118-bus professor set; 118-bus v2 (stealthy) |
| Split | random; unseen topology; unseen topology with more trips; unseen attack centre; training-set size {10, 25, 50, 100%} (the inductive analogue of DHGNN's label-rate study) |
| Model | MLP, CNN, GCN, GGNN, GGNN+GAT, HGNN, DHGNN, Affinity-DHGNN, physics oracle |
| HGNN ablation | hyperedge sources: star1 / star2 / kNN(x) / all; $w_e$ uniform vs admittance; with/without deviation readout |
| DHGNN ablation | no dynamic (static H only); no k-means; no kNN; no physical stars; vertex conv → mean pooling; edge conv → mean; $k \in \{4,8,16\}$; $C \in \{4,8,16\}$; layers 1–4 |
| Affinity ablation | Euclidean kNN vs learned $S^l$; $N(i)$ = physical / 3-hop / all; ReLU vs LeakyReLU; hard top-k vs soft weights |
| Scaling | global vs per-bus (already decisive on 14-bus) |

Statistics: paired comparison over seeds and splits (Wilcoxon signed-rank or paired bootstrap CI). A model
"wins" only if the CI of the difference excludes 0.

---

## 4. Order of work

Each phase ends with an exit criterion, so the work can stop at any point with a usable result.

| Phase | Work | Exit criterion |
|---|---|---|
| **0. Environment** | Install Python 3.11, create `.venv`, `pip install -e .`, fix `.vscode` interpreter path, add GitHub Actions running the fast tier | `pytest -m "not slow"` green locally and in CI |
| **1. Evaluation and data fixes** | Val-tuned threshold, PR-AUC, tie-aware AUC; islanded-bus mask; metadata-rich dataset format; topology table; physics-oracle baseline; run per-bus scaling on 118 (README's next step); settle README open questions 1–3 with the advisor | Detectability ceiling for the 118-bus set is known. Snapshot FAR is no longer 1.0 |
| **2. Refactor** ✅ 2026-11-29 | `GraphBatch`, `forward(batch)`, single runner, test markers, golden regression | Pre/post-refactor equality and golden tests pass (20/20 model runs bit-identical) |
| **3. HGNN** ✅ 2026-11-29 | Builders, HGNNConv, static multi-modal H, deviation readout, tests in §3.2–3.3 | §2.2 exit criterion on Li 14-bus: **partly met**. Beats GCN; within 2 points of GGNN on ROC-AUC, not on PR-AUC/F1. Multi-modal H hurt (results/hgnn_li2023_summary.md) |
| **4. DHGNN** ✅ 2026-11-29 | kNN + k-means construction, VertexConv, EdgeConv | Beats HGNN on ≥ 1 topology-change scenario, or the ablation explains why not: **met** (results/dhgnn_li2023_summary.md) |
| **5. Advisor's affinity model** ✅ 14-bus, 2026-11-29 | $S^l$, soft membership, design points in §2.4 | Gradient test passes; Euclidean-vs-learned ablation done: **met on 14-bus**; 118-bus (2026-11-30) on candidates A and B40: local N(i) still best, non-local costs 0.4–1.3 ROC-AUC (results/affinity_li2023_summary.md, results/p5_118_summary.md). DHGNN on B40 pending |
| **6. Thesis experiments** | Experiment matrix (§3.6), figures (§2.6), 118-bus v2 | Tables with mean ± std and significance; all figures generated by one script from `results/` |

Don't start Phases 3–5 on the current 118-bus dataset alone. Until Phase 1 shows the signal is detectable
there, use the Li 14-bus scenarios, the strength sweep and 118-bus v2 to compare models.

---

## 5. Questions for the advisor

1. Slide 5: is $N(i)$ the physical neighbourhood or all buses? Is ReLU intentional, or would LeakyReLU (as in GAT) be fine?
2. Slide 6: does $\sum_{e\in E}$ mean all hyperedges incident to $v$? Is $z_e$ meant to be DHGNN's vertex convolution, or a simpler mean?
3. 118-bus data: may we build a v2 generator (transformers as edges, stealthy attacks, metadata) and keep the original as a baseline?
4. Should the main contribution be evaluated on detection, localisation (which bus), or both?
5. Is case300 (or a distribution feeder) in scope for the scalability chapter?
