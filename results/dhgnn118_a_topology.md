# Results: dhgnn118_a_topology

Data `fdia118_attack020.npz`, split `topology`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 20:32.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `7a7097049b5d8038`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dhgnn | 0.429 ± 0.008 | 0.908 ± 0.008 | 0.392 ± 0.009 | 0.571 ± 0.005 | 0.489 ± 0.061 | 0.391 ± 0.040 | 0.609 ± 0.040 | 0.005 ± 0.002 | 0.989 ± 0.002 | 0.593 ± 0.060 | 0.211 ± 0.080 |
| dhgnn@star_only | 0.446 ± 0.025 | 0.915 ± 0.005 | 0.422 ± 0.020 | 0.574 ± 0.029 | 0.548 ± 0.031 | 0.382 ± 0.047 | 0.618 ± 0.047 | 0.003 ± 0.001 | 0.990 ± 0.001 | 0.564 ± 0.034 | 0.154 ± 0.047 |
