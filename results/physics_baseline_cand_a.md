# Physics reference detector: physics_baseline_cand_a

Data `fdia118_attack020.npz`, split `random`, seed 0, sigma 0.00566, run 2026-11-29 19:13.
AC WLS state estimation with the true network model (lines + transformers); bus score = rN_P^2 + rN_Q^2 (normalized residuals); threshold tuned for F1 on validation.

| f1 | roc_auc | pr_auc | top1_localization | precision | recall | MAR | FAR | sample_detection_rate | sample_false_alarm_rate |
|---|---|---|---|---|---|---|---|---|---|
| 0.185 | 0.859 | 0.086 | 0.421 | 0.128 | 0.332 | 0.668 | 0.023 | 0.349 | 0.054 |

Snapshot-level bad-data detection (chi-square test on J, all snapshots):

| Confidence | Attacked snapshots flagged | Clean snapshots flagged |
|---|---|---|
| 95% | 0.487 | 0.211 |
| 99% | 0.396 | 0.147 |

Mean J/dof: clean 1.112, attacked 1.373. Attacked islanded buses excluded from test metrics: 0.
