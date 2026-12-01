# Results: affinity118_a_topology

Data `fdia118_attack020.npz`, split `topology`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 16:53.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `7a7097049b5d8038`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.444 ± 0.008 | 0.908 ± 0.010 | 0.423 ± 0.017 | 0.585 ± 0.010 | 0.482 ± 0.052 | 0.418 ± 0.030 | 0.582 ± 0.030 | 0.005 ± 0.001 | 0.989 ± 0.001 | 0.618 ± 0.037 | 0.232 ± 0.047 |
| affinity@gatv2_all | 0.420 ± 0.009 | 0.901 ± 0.003 | 0.391 ± 0.029 | 0.572 ± 0.017 | 0.481 ± 0.051 | 0.379 ± 0.030 | 0.621 ± 0.030 | 0.004 ± 0.001 | 0.989 ± 0.000 | 0.597 ± 0.032 | 0.235 ± 0.056 |
| affinity@gatv2_khop3 | 0.432 ± 0.010 | 0.903 ± 0.009 | 0.396 ± 0.039 | 0.574 ± 0.021 | 0.497 ± 0.099 | 0.401 ± 0.054 | 0.599 ± 0.054 | 0.005 ± 0.003 | 0.989 ± 0.003 | 0.624 ± 0.059 | 0.265 ± 0.103 |
