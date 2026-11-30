# Physics reference detector vs attack magnitude (positive control)

600 clean snapshots from `fdia_dataset_ieee118.npz`, re-attacked with the generator's pattern
(a load bus + random subset of its neighbours, P += s*m, Q += s*m/2, m uniform in [max/4, max] pu,
50% of snapshots attacked), seed 0. Detector: AC WLS state estimation + normalized residuals with
the true network model (`src/fdia/physics.py`), noise std 0.004*sqrt(2). Run 2026-11-29.

| Max attack (pu) | ROC-AUC | PR-AUC | Top-1 localization | BDD 99%: attacked flagged | BDD 99%: clean flagged |
|---|---|---|---|---|---|
| **0.02 (generator max)** | **0.529** | 0.012 | 0.029 | 0.142 | 0.141 |
| 0.05 | 0.666 | 0.029 | 0.117 | 0.155 | 0.141 |
| 0.1 | 0.785 | 0.069 | 0.259 | 0.204 | 0.141 |
| 0.2 | 0.867 | 0.124 | 0.430 | 0.424 | 0.141 |
| 0.5 | 0.915 | 0.176 | 0.618 | 0.796 | 0.141 |
| 1.0 | 0.933 | 0.184 | 0.667 | 0.961 | 0.141 |

Reading: the detector works (detection rises steadily with magnitude), so its near-chance result on
the original data (`physics_baseline_random.md`, ROC-AUC 0.549) is a property of the data: at the
generator's 0.005-0.02 pu the attacks are hidden by measurement noise, mainly because every bus also
reports its voltage angle with the same noise, which lets state estimation absorb the injected power
into a small angle shift (see `tests/test_physics.py::test_angle_measurements_hide_injection_attacks`).
The 14% false-alarm rate on clean snapshots comes from the heavy-tailed (Student-t) noise.
