# Physics reference detector: physics_baseline_random

Data `fdia_dataset_ieee118.npz`, split `random`, seed 0, sigma 0.00566, run 2026-11-29 16:49.
AC WLS state estimation with the true network model (lines + transformers); bus score = rN_P^2 + rN_Q^2 (normalized residuals); threshold tuned for F1 on validation.

| f1 | roc_auc | pr_auc | top1_localization | precision | recall | MAR | FAR | sample_detection_rate | sample_false_alarm_rate |
|---|---|---|---|---|---|---|---|---|---|
| 0.022 | 0.549 | 0.012 | 0.019 | 0.012 | 0.097 | 0.903 | 0.077 | 0.770 | 0.734 |

Snapshot-level bad-data detection (chi-square test on J, all snapshots):

| Confidence | Attacked snapshots flagged | Clean snapshots flagged |
|---|---|---|
| 95% | 0.213 | 0.211 |
| 99% | 0.143 | 0.147 |

Mean J/dof: clean 1.112, attacked 1.155. Attacked islanded buses excluded from test metrics: 0.
