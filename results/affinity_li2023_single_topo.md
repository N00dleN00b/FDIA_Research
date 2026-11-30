# Results: affinity_li2023_single_topo

Data `li2023_single_topo.npz`, split `random`, scaling `per_bus`, seeds [1, 2, 3], run 2026-11-29 21:05.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `6554adb` (uncommitted changes), data sha256 `a026321229f610c7`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.834 ± 0.004 | 0.975 ± 0.000 | 0.908 ± 0.005 | 0.960 ± 0.010 | 0.856 ± 0.027 | 0.813 ± 0.023 | 0.187 ± 0.023 | 0.023 ± 0.005 | 0.954 ± 0.002 | 0.913 ± 0.024 | 0.106 ± 0.023 |
| affinity@no_star | 0.834 ± 0.004 | 0.976 ± 0.001 | 0.911 ± 0.003 | 0.960 ± 0.005 | 0.844 ± 0.011 | 0.824 ± 0.003 | 0.176 ± 0.003 | 0.025 ± 0.001 | 0.954 ± 0.001 | 0.907 ± 0.008 | 0.108 ± 0.013 |
| affinity@gat_all | 0.789 ± 0.003 | 0.961 ± 0.000 | 0.869 ± 0.004 | 0.956 ± 0.006 | 0.801 ± 0.019 | 0.778 ± 0.015 | 0.222 ± 0.015 | 0.032 ± 0.003 | 0.941 ± 0.001 | 0.915 ± 0.003 | 0.139 ± 0.020 |
| affinity@gatv2_all | 0.803 ± 0.005 | 0.966 ± 0.002 | 0.882 ± 0.003 | 0.961 ± 0.003 | 0.797 ± 0.025 | 0.809 ± 0.017 | 0.191 ± 0.017 | 0.034 ± 0.005 | 0.944 ± 0.002 | 0.923 ± 0.011 | 0.154 ± 0.017 |
| affinity@gatv2_khop3 | 0.798 ± 0.002 | 0.965 ± 0.002 | 0.879 ± 0.003 | 0.955 ± 0.004 | 0.801 ± 0.027 | 0.796 ± 0.026 | 0.204 ± 0.026 | 0.033 ± 0.005 | 0.943 ± 0.001 | 0.912 ± 0.017 | 0.160 ± 0.024 |
