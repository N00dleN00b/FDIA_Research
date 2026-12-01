# Results: affinity118_b40_random

Data `li2023_case118_multi_topo40.npz`, split `random`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 18:06.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `e6a00277adb3f496`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.607 ± 0.021 | 0.948 ± 0.004 | 0.637 ± 0.021 | 0.951 ± 0.008 | 0.686 ± 0.025 | 0.546 ± 0.028 | 0.454 ± 0.028 | 0.009 ± 0.001 | 0.977 ± 0.001 | 0.947 ± 0.010 | 0.213 ± 0.019 |
| affinity@gatv2_all | 0.566 ± 0.012 | 0.938 ± 0.005 | 0.590 ± 0.015 | 0.945 ± 0.006 | 0.623 ± 0.021 | 0.521 ± 0.036 | 0.479 ± 0.036 | 0.011 ± 0.002 | 0.974 ± 0.001 | 0.947 ± 0.019 | 0.254 ± 0.053 |
| affinity@gatv2_khop3 | 0.560 ± 0.010 | 0.936 ± 0.002 | 0.588 ± 0.011 | 0.953 ± 0.004 | 0.610 ± 0.003 | 0.517 ± 0.017 | 0.483 ± 0.017 | 0.011 ± 0.000 | 0.973 ± 0.001 | 0.951 ± 0.010 | 0.231 ± 0.003 |
