# Results: dhgnn118_a_random

Data `fdia118_attack020.npz`, split `random`, scaling `per_bus`, seeds [0, 1, 2], run 2026-11-30 19:46.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `847d172`, data sha256 `7a7097049b5d8038`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dhgnn | 0.445 ± 0.022 | 0.905 ± 0.009 | 0.416 ± 0.029 | 0.593 ± 0.027 | 0.538 ± 0.064 | 0.381 ± 0.003 | 0.619 ± 0.003 | 0.004 ± 0.001 | 0.990 ± 0.001 | 0.543 ± 0.009 | 0.154 ± 0.035 |
| dhgnn@star_only | 0.471 ± 0.025 | 0.911 ± 0.013 | 0.466 ± 0.024 | 0.587 ± 0.036 | 0.581 ± 0.027 | 0.397 ± 0.028 | 0.603 ± 0.028 | 0.003 ± 0.000 | 0.991 ± 0.000 | 0.545 ± 0.044 | 0.117 ± 0.001 |
