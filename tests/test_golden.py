"""Golden regression: fixed data + seed must keep giving the stored numbers.

Any code change that silently changes results (data handling, training loop, metrics, model
init order) fails here. If a change is *meant* to alter results, regenerate the goldens and say
why in the commit message:
    FDIA_UPDATE_GOLDEN=1 python -m pytest -m slow tests/test_golden.py

Slow tier (~1-2 min): python -m pytest -m slow
"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "li2023_single_topo.npz"
GOLDEN = Path(__file__).parent / "golden" / "li2023_single_topo.json"
MODELS = ["prior", "mlp", "cnn", "gcn", "ggnn", "ggnn_gat"]
KEYS = ["f1", "roc_auc", "pr_auc", "MAR", "FAR"]
TOL = 0.02          # absolute; covers float differences across CPUs / torch builds, not real behaviour changes

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def results():
    if not DATA.exists():
        pytest.skip(f"{DATA.name} not present")
    from fdia.experiment import ExperimentConfig, run
    cfg = ExperimentConfig(data=str(DATA), models=MODELS, seeds=[0], frac=(0.675, 0.075, 0.25),
                           norm="per_bus", epochs=5, patience=5, hidden=32)
    runs = run(cfg, "cpu", log=lambda s: None)["runs"]
    return {m: {k: runs[m][0][k] for k in KEYS} for m in MODELS}


def test_matches_golden(results):
    if os.environ.get("FDIA_UPDATE_GOLDEN"):
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(results, indent=2) + "\n")
        pytest.skip("golden file rewritten")
    golden = json.loads(GOLDEN.read_text())
    bad = [f"{m}.{k}: got {results[m][k]:.4f}, golden {golden[m][k]:.4f}"
           for m in MODELS for k in KEYS if abs(results[m][k] - golden[m][k]) > TOL]
    assert not bad, "results changed:\n" + "\n".join(bad)
