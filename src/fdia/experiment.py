"""One config-driven experiment runner used by every script.

An experiment = one dataset x one split protocol x several models x several seeds.
`run()` trains and evaluates everything; `save()` writes results/<tag>.json (config, provenance,
per-run metrics, mean/std summary) and results/<tag>.md (table).

Configs can live in JSON files (configs/*.json) so a results file can always be regenerated:
    python scripts/run_baselines.py --config configs/baselines_random_perbus.json
"""
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .train import fit, prepare

ROOT = Path(__file__).resolve().parents[2]

# metric key -> table column header (order = column order)
COLUMNS = {
    "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "top1_localization": "Top-1 loc.",
    "precision": "Precision", "recall": "Recall", "MAR": "MAR", "FAR": "FAR", "accuracy": "Node acc",
    "sample_detection_rate": "Snapshot detect rate", "sample_false_alarm_rate": "Snapshot false alarm",
}
SUMMARY_KEYS = list(COLUMNS) + ["sample_accuracy"]


@dataclass
class ExperimentConfig:
    data: str
    models: list = field(default_factory=lambda: ["prior", "mlp", "cnn", "gcn", "ggnn", "ggnn_gat"])
    split: str = "random"                     # random | topology
    seeds: list = field(default_factory=lambda: [0])
    frac: tuple = (0.7, 0.15, 0.15)
    norm: str = "global"                      # global | per_bus
    adj: str = "log"                          # log | binary | raw
    nan_mode: str = "mask"                    # mask | zero
    epochs: int = 100
    patience: int = 15
    lr: float = 1e-3
    bs: int = 64
    hidden: int = 64
    select: str = "pr_auc"                    # early stopping metric: pr_auc | f1
    threshold: str = "val"                    # val | zero
    model_kw: dict = field(default_factory=dict)   # per-model settings, e.g. {"hgnn@star1": {"edges": ["star1"]}}
    tag: str = None

    LEGACY = {"select": "f1", "threshold": "zero", "nan_mode": "zero"}   # reproduces October 2026 tables

    @classmethod
    def from_json(cls, path, **overrides):
        d = json.loads(Path(path).read_text())
        d.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**d)

    def to_dict(self):
        d = asdict(self); d["frac"] = list(self.frac); return d

    def train_kwargs(self):
        return dict(epochs=self.epochs, lr=self.lr, bs=self.bs, patience=self.patience,
                    hidden=self.hidden, select=self.select, threshold=self.threshold)

    def __post_init__(self):
        self.frac = tuple(self.frac)
        if self.data and not Path(self.data).is_absolute() and not Path(self.data).exists():
            cand = ROOT / self.data
            if cand.exists():
                self.data = str(cand)
        assert self.split in ("random", "topology") and self.select in ("pr_auc", "f1") \
            and self.threshold in ("val", "zero") and self.nan_mode in ("mask", "zero"), "bad config value"


def provenance(data_path):
    """Enough to tell later exactly which code and data produced a result."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    h = hashlib.sha256()
    with open(data_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    # core.autocrlf=true: the repo lives on Windows (CRLF working files) but often runs from WSL,
    # whose git would otherwise report every file as modified.
    dirty = git("-c", "core.autocrlf=true", "status", "--porcelain", "--untracked-files=no")
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(dirty),
            "data_sha256": h.hexdigest()[:16], "torch": torch.__version__, "numpy": np.__version__,
            "run_at": time.strftime("%Y-%m-%d %H:%M")}


def run(cfg, device=None, log=print):
    """Train/evaluate every (seed, model). Returns dict(config, provenance, runs, summary, data_info)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    runs, info = {}, {}
    for seed in cfg.seeds:
        data = prepare(cfg.data, cfg.split, seed, cfg.adj, cfg.frac, cfg.norm, nan_mode=cfg.nan_mode)
        if not info:
            tr, va, te = data.splits
            info = {"train": len(tr), "val": len(va), "test": len(te), "nan_rows": data.n_nan,
                    "topologies": int(len(data.A_table)), "device": device}
            log(f"samples train/val/test = {len(tr)}/{len(va)}/{len(te)}  NaN rows: {data.n_nan}  "
                f"topologies: {info['topologies']}  device: {device}")
        for m in cfg.models:
            _, test, _ = fit(m, data, seed=seed, device=device, verbose=False,
                             **{**cfg.train_kwargs(), **cfg.model_kw.get(m, {})})
            runs.setdefault(m, []).append(test)
            log(f"{m:14s} seed {seed}: F1 {test['f1']:.3f}  ROC-AUC {test['roc_auc']:.3f}  PR-AUC {test['pr_auc']:.3f}  "
                f"MAR {test['MAR']:.3f}  FAR {test['FAR']:.4f}  ({test['train_seconds']}s)")
    return {"config": cfg.to_dict(), "provenance": provenance(cfg.data), "data_info": info,
            "runs": runs, "summary": summarize(runs)}


def summarize(runs, keys=SUMMARY_KEYS):
    return {m: {k: {"mean": float(np.mean([r[k] for r in rs])), "std": float(np.std([r[k] for r in rs]))}
                for k in keys} for m, rs in runs.items()}


def markdown(result, title=None):
    c, p = result["config"], result["provenance"]
    multi = len(c["seeds"]) > 1
    fmt = lambda d: f"{d['mean']:.3f}" + (f" ± {d['std']:.3f}" if multi else "")
    lines = [f"# Results: {title or c.get('tag') or 'experiment'}", "",
             f"Data `{Path(c['data']).name}`, split `{c['split']}`, scaling `{c['norm']}`, seeds {c['seeds']}, run {p['run_at']}.", "",
             f"Early stopping on val `{c['select']}`; decision threshold `{c['threshold']}`; islanded buses `{c['nan_mode']}`. "
             f"Code `{p['git_commit']}`{' (uncommitted changes)' if p['git_dirty'] else ''}, data sha256 `{p['data_sha256']}`.", "",
             "Per-bus metrics on the test set. Positive class = attacked bus. `prior` = measurement-free location prior.", "",
             "| Model | " + " | ".join(COLUMNS.values()) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
    for m, s in result["summary"].items():
        lines.append(f"| {m} | " + " | ".join(fmt(s[k]) for k in COLUMNS) + " |")
    return "\n".join(lines) + "\n"


def save(result, tag, out_dir=None):
    out = Path(out_dir or ROOT / "results"); out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps(result, indent=2, default=str))
    (out / f"{tag}.md").write_text(markdown(result, tag))
    return out / f"{tag}.md"
