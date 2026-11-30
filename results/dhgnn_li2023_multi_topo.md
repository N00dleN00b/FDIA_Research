# Results: dhgnn_li2023_multi_topo

Data `li2023_multi_topo.npz`, split `random`, scaling `per_bus`, seeds [1, 2, 3], run 2026-11-29 21:00.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `13ac839` (uncommitted changes), data sha256 `8e393268ae610611`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dhgnn | 0.853 ± 0.005 | 0.972 ± 0.003 | 0.931 ± 0.007 | 0.992 ± 0.003 | 0.871 ± 0.011 | 0.837 ± 0.002 | 0.163 ± 0.002 | 0.039 ± 0.002 | 0.932 ± 0.001 | 0.984 ± 0.004 | 0.134 ± 0.018 |
| dhgnn@star_only | 0.871 ± 0.007 | 0.979 ± 0.002 | 0.947 ± 0.005 | 0.997 ± 0.001 | 0.875 ± 0.018 | 0.868 ± 0.009 | 0.132 ± 0.009 | 0.039 ± 0.007 | 0.939 ± 0.003 | 0.988 ± 0.003 | 0.160 ± 0.032 |
| dhgnn@no_attention | 0.812 ± 0.002 | 0.958 ± 0.001 | 0.901 ± 0.001 | 0.989 ± 0.004 | 0.803 ± 0.009 | 0.821 ± 0.014 | 0.179 ± 0.014 | 0.063 ± 0.003 | 0.909 ± 0.003 | 0.981 ± 0.005 | 0.157 ± 0.027 |
