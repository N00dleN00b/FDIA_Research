# Results: affinity118_b40_topology

Data `li2023_case118_multi_topo40.npz`, split `topology`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 19:04.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `e6a00277adb3f496`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.596 ± 0.006 | 0.934 ± 0.003 | 0.607 ± 0.013 | 0.932 ± 0.007 | 0.652 ± 0.023 | 0.549 ± 0.020 | 0.451 ± 0.020 | 0.010 ± 0.001 | 0.976 ± 0.001 | 0.933 ± 0.008 | 0.256 ± 0.034 |
| affinity@gatv2_all | 0.548 ± 0.004 | 0.921 ± 0.009 | 0.548 ± 0.014 | 0.919 ± 0.010 | 0.586 ± 0.008 | 0.515 ± 0.010 | 0.485 ± 0.010 | 0.012 ± 0.001 | 0.972 ± 0.001 | 0.929 ± 0.006 | 0.304 ± 0.012 |
| affinity@gatv2_khop3 | 0.517 ± 0.004 | 0.916 ± 0.010 | 0.516 ± 0.008 | 0.894 ± 0.005 | 0.564 ± 0.029 | 0.479 ± 0.018 | 0.521 ± 0.018 | 0.013 ± 0.002 | 0.971 ± 0.002 | 0.931 ± 0.024 | 0.302 ± 0.035 |
