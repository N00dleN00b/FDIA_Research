# Results: affinity118_a_random

Data `fdia118_attack020.npz`, split `random`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 16:25.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `7a7097049b5d8038`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.457 ± 0.012 | 0.906 ± 0.005 | 0.440 ± 0.014 | 0.578 ± 0.020 | 0.547 ± 0.051 | 0.395 ± 0.012 | 0.605 ± 0.012 | 0.004 ± 0.001 | 0.990 ± 0.001 | 0.554 ± 0.003 | 0.137 ± 0.035 |
| affinity@gatv2_all | 0.421 ± 0.021 | 0.902 ± 0.003 | 0.415 ± 0.010 | 0.575 ± 0.004 | 0.530 ± 0.049 | 0.356 ± 0.043 | 0.644 ± 0.043 | 0.003 ± 0.001 | 0.990 ± 0.000 | 0.525 ± 0.055 | 0.139 ± 0.031 |
| affinity@gatv2_khop3 | 0.430 ± 0.018 | 0.897 ± 0.003 | 0.408 ± 0.024 | 0.577 ± 0.013 | 0.495 ± 0.010 | 0.381 ± 0.024 | 0.619 ± 0.024 | 0.004 ± 0.000 | 0.989 ± 0.000 | 0.566 ± 0.013 | 0.198 ± 0.016 |
