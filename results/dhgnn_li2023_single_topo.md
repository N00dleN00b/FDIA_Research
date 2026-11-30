# Results: dhgnn_li2023_single_topo

Data `li2023_single_topo.npz`, split `random`, scaling `per_bus`, seeds [1, 2, 3], run 2026-11-29 20:27.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `13ac839`, data sha256 `a026321229f610c7`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dhgnn | 0.829 ± 0.011 | 0.973 ± 0.000 | 0.909 ± 0.005 | 0.972 ± 0.005 | 0.847 ± 0.031 | 0.814 ± 0.008 | 0.186 ± 0.008 | 0.024 ± 0.005 | 0.953 ± 0.002 | 0.930 ± 0.014 | 0.135 ± 0.036 |
| dhgnn@star_only | 0.837 ± 0.011 | 0.977 ± 0.002 | 0.920 ± 0.007 | 0.981 ± 0.001 | 0.857 ± 0.041 | 0.820 ± 0.018 | 0.180 ± 0.018 | 0.023 ± 0.007 | 0.955 ± 0.002 | 0.933 ± 0.020 | 0.130 ± 0.038 |
| dhgnn@no_attention | 0.778 ± 0.008 | 0.958 ± 0.002 | 0.864 ± 0.007 | 0.958 ± 0.011 | 0.814 ± 0.006 | 0.746 ± 0.018 | 0.254 ± 0.018 | 0.028 ± 0.003 | 0.940 ± 0.002 | 0.907 ± 0.007 | 0.153 ± 0.022 |
