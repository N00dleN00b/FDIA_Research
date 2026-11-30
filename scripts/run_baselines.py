"""Train and evaluate detectors; write results/<tag>.json and results/<tag>.md.

Usage:
    python scripts/run_baselines.py                                   # all models, random split, 1 seed
    python scripts/run_baselines.py --split topology                  # test on unseen topologies
    python scripts/run_baselines.py --models gcn ggnn_gat --seeds 0 1 2 3 4
    python scripts/run_baselines.py --data data/small.npz --epochs 5  # quick smoke run
    python scripts/run_baselines.py --config configs/baselines_random_perbus.json   # rerun a saved config
    python scripts/run_baselines.py --legacy                          # reproduce the October 2026 tables

Command-line flags override values from --config.
"""
import argparse
from dataclasses import fields

from fdia.experiment import ROOT, ExperimentConfig, run, save
from fdia.models import MODELS

p = argparse.ArgumentParser()
p.add_argument("--config", help="JSON file with ExperimentConfig fields")
p.add_argument("--data")
p.add_argument("--models", nargs="+", help=f"any of {list(MODELS)}, optionally with an @variant label defined in the config's model_kw")
p.add_argument("--split", choices=["random", "topology"])
p.add_argument("--seeds", nargs="+", type=int)
p.add_argument("--epochs", type=int)
p.add_argument("--patience", type=int)
p.add_argument("--lr", type=float)
p.add_argument("--bs", type=int)
p.add_argument("--hidden", type=int)
p.add_argument("--adj", choices=["log", "binary", "raw"])
p.add_argument("--frac", nargs=3, type=float,
               help="train/val/test fractions, e.g. 0.675 0.075 0.25 for Li et al.'s 75/25 split")
p.add_argument("--norm", choices=["global", "per_bus"], help="feature scaling (per_bus = each bus vs its own normal range)")
p.add_argument("--select", choices=["pr_auc", "f1"],
               help="validation metric for early stopping (f1 = F1 at logit 0, the original behaviour)")
p.add_argument("--threshold", choices=["val", "zero"],
               help="decision threshold: tuned for F1 on validation (default) or logit 0 (original)")
p.add_argument("--nan-mode", dest="nan_mode", choices=["mask", "zero"],
               help="islanded buses: mask + indicator feature (default) or set to 0 (original)")
p.add_argument("--legacy", action="store_true",
               help="shorthand for --select f1 --threshold zero --nan-mode zero (reproduces the October tables)")
p.add_argument("--tag")
a = p.parse_args()

overrides = {f.name: getattr(a, f.name) for f in fields(ExperimentConfig) if getattr(a, f.name, None) is not None}
if a.legacy:
    overrides.update(ExperimentConfig.LEGACY)
if a.config:
    cfg = ExperimentConfig.from_json(a.config, **overrides)
else:
    overrides.setdefault("data", str(ROOT / "data" / "fdia_dataset_ieee118.npz"))
    cfg = ExperimentConfig(**overrides)
cfg.tag = cfg.tag or f"baselines_{cfg.split}"

print(f"data={cfg.data}  split={cfg.split}  seeds={cfg.seeds}  models={cfg.models}")
result = run(cfg)
path = save(result, cfg.tag)
print("\n" + path.read_text())
print(f"Saved results/{cfg.tag}.json and results/{cfg.tag}.md")
