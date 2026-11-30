"""Physics reference detector on the professor's 118-bus dataset: AC WLS state estimation + BDD.

Uses the true network model (lines + transformers) and the generator's noise level. No training:
only the bus-level decision threshold is tuned, on the validation split, exactly as for the
learned models, so the numbers are directly comparable with results/baselines_*.md.

Usage:
    python scripts/physics_baseline.py                       # random split, seed 0
    python scripts/physics_baseline.py --split topology
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fdia import data as D, physics as P  # noqa: E402
from fdia.metrics import best_threshold, node_metrics  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default=str(ROOT / "data" / "fdia_dataset_ieee118.npz"))
p.add_argument("--case", default="case118")
p.add_argument("--split", default="random", choices=["random", "topology"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--sigma", type=float, default=0.004 * np.sqrt(2),
               help="noise std; generator uses Student-t(df=4) * 0.004, whose std is 0.004*sqrt(2)")
p.add_argument("--tag", default=None)
a = p.parse_args()
tag = a.tag or f"physics_baseline_{a.split}"

X, A, Y = D.load_npz(a.data)
print(f"{len(X)} snapshots; running AC state estimation on each ...", flush=True)
t0 = time.time()
model = P.load_model(a.case)
out = P.score_dataset(X, A, model, a.sigma, progress=lambda s, n: print(f"  {s}/{n}  ({time.time() - t0:.0f}s)", flush=True))
score, J, dof = out["bus_score"], out["J"], out["dof"]
print(f"done in {time.time() - t0:.0f}s; {out['topologies']} topologies, {out['ambiguous_lines']} ambiguous parallel-line statuses")

tr, va, te = D.make_splits(A, a.split, a.seed)
thr = best_threshold(score[va], Y[va])
m = node_metrics(score[te], Y[te], thr)
excluded = int((np.isnan(score[te]) & (Y[te] == 1)).sum())

# Snapshot-level bad-data detection: chi-square test at 95% and 99%
att = Y.max(1) == 1
bdd = {}
for conf in [0.95, 0.99]:
    flag = J > chi2.ppf(conf, dof)
    bdd[f"{conf:.0%}"] = {"detected_attacked": float(flag[att].mean()), "alarm_on_clean": float(flag[~att].mean())}
J_ratio = J / dof

res = {"config": vars(a), "test_metrics": m, "bdd": bdd,
       "J_over_dof": {"clean_mean": float(J_ratio[~att].mean()), "attacked_mean": float(J_ratio[att].mean())},
       "attacked_buses_excluded_islanded": excluded, "ambiguous_lines": out["ambiguous_lines"]}
out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)
(out_dir / f"{tag}.json").write_text(json.dumps(res, indent=2))

keys = ["f1", "roc_auc", "pr_auc", "top1_localization", "precision", "recall", "MAR", "FAR", "sample_detection_rate", "sample_false_alarm_rate"]
lines = [f"# Physics reference detector: {tag}", "",
         f"Data `{Path(a.data).name}`, split `{a.split}`, seed {a.seed}, sigma {a.sigma:.5f}, run {time.strftime('%Y-%m-%d %H:%M')}.",
         "AC WLS state estimation with the true network model (lines + transformers); bus score = "
         "rN_P^2 + rN_Q^2 (normalized residuals); threshold tuned for F1 on validation.", "",
         "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys),
         "| " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |", "",
         "Snapshot-level bad-data detection (chi-square test on J, all snapshots):", "",
         "| Confidence | Attacked snapshots flagged | Clean snapshots flagged |", "|---|---|---|"]
lines += [f"| {c} | {v['detected_attacked']:.3f} | {v['alarm_on_clean']:.3f} |" for c, v in bdd.items()]
lines += ["", f"Mean J/dof: clean {res['J_over_dof']['clean_mean']:.3f}, attacked {res['J_over_dof']['attacked_mean']:.3f}. "
          f"Attacked islanded buses excluded from test metrics: {excluded}."]
(out_dir / f"{tag}.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
