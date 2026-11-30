# Results: affinity_li2023_multi_topo

Data `li2023_multi_topo.npz`, split `random`, scaling `per_bus`, seeds [1, 2, 3], run 2026-11-29 21:25.

Early stopping on val `pr_auc`; decision threshold `val`; islanded buses `mask`. Code `6554adb` (uncommitted changes), data sha256 `8e393268ae610611`.

Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.

| Model | F1 | ROC-AUC | PR-AUC | Top-1 loc. | Precision | Recall | MAR | FAR | Node acc | Snapshot detect rate | Snapshot false alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| affinity | 0.861 ± 0.002 | 0.975 ± 0.001 | 0.935 ± 0.003 | 0.995 ± 0.003 | 0.873 ± 0.019 | 0.850 ± 0.015 | 0.150 ± 0.015 | 0.039 ± 0.007 | 0.935 ± 0.003 | 0.980 ± 0.005 | 0.085 ± 0.021 |
| affinity@no_star | 0.864 ± 0.002 | 0.976 ± 0.000 | 0.938 ± 0.001 | 0.996 ± 0.001 | 0.879 ± 0.008 | 0.851 ± 0.012 | 0.149 ± 0.012 | 0.037 ± 0.004 | 0.936 ± 0.002 | 0.983 ± 0.004 | 0.088 ± 0.014 |
| affinity@gat_all | 0.826 ± 0.007 | 0.963 ± 0.003 | 0.908 ± 0.005 | 0.991 ± 0.005 | 0.823 ± 0.010 | 0.829 ± 0.005 | 0.171 ± 0.005 | 0.056 ± 0.005 | 0.917 ± 0.005 | 0.977 ± 0.007 | 0.089 ± 0.010 |
| affinity@gatv2_all | 0.835 ± 0.003 | 0.968 ± 0.002 | 0.916 ± 0.004 | 0.991 ± 0.001 | 0.831 ± 0.004 | 0.840 ± 0.005 | 0.160 ± 0.005 | 0.054 ± 0.004 | 0.921 ± 0.003 | 0.979 ± 0.001 | 0.094 ± 0.008 |
| affinity@gatv2_khop3 | 0.833 ± 0.002 | 0.966 ± 0.002 | 0.914 ± 0.001 | 0.990 ± 0.002 | 0.839 ± 0.009 | 0.827 ± 0.006 | 0.173 ± 0.006 | 0.050 ± 0.002 | 0.921 ± 0.002 | 0.977 ± 0.004 | 0.078 ± 0.014 |
