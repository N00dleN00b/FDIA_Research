"""The experiment runner: configs round-trip, results carry provenance, legacy mode is exact."""
import json

import numpy as np
import pytest
from fdia.experiment import ExperimentConfig, markdown, run, save
from fdia.train import fit, prepare


def test_config_json_round_trip(tmp_path, toy_dataset):
    cfg = ExperimentConfig(data=str(toy_dataset), models=["mlp"], seeds=[0, 1], norm="per_bus")
    f = tmp_path / "c.json"; f.write_text(json.dumps(cfg.to_dict()))
    back = ExperimentConfig.from_json(f)
    assert back == cfg
    assert ExperimentConfig.from_json(f, epochs=3).epochs == 3      # overrides win


def test_bad_config_value_is_rejected(toy_dataset):
    with pytest.raises(AssertionError):
        ExperimentConfig(data=str(toy_dataset), split="by_magic")


def test_run_and_save(tmp_path, toy_dataset):
    cfg = ExperimentConfig(data=str(toy_dataset), models=["prior", "mlp"], seeds=[0, 1], epochs=3, hidden=8, tag="t")
    res = run(cfg, "cpu", log=lambda s: None)
    assert set(res["runs"]) == {"prior", "mlp"} and len(res["runs"]["mlp"]) == 2
    assert len(res["provenance"]["data_sha256"]) == 16 and res["data_info"]["topologies"] == 2
    md = save(res, "t", tmp_path).read_text()
    assert "| prior |" in md and "±" in md and "PR-AUC" in md
    saved = json.loads((tmp_path / "t.json").read_text())
    assert saved["config"]["models"] == ["prior", "mlp"]


def test_runner_equals_direct_fit(toy_dataset):
    """The runner adds bookkeeping only: same numbers as calling fit() yourself."""
    cfg = ExperimentConfig(data=str(toy_dataset), models=["gcn"], seeds=[0], epochs=5, hidden=8)
    r = run(cfg, "cpu", log=lambda s: None)["runs"]["gcn"][0]
    _, t, _ = fit("gcn", prepare(toy_dataset), seed=0, verbose=False, **cfg.train_kwargs())
    for k in ["f1", "roc_auc", "pr_auc", "threshold"]:
        assert r[k] == t[k]


def test_legacy_config_sets_original_behaviour(toy_dataset):
    cfg = ExperimentConfig(data=str(toy_dataset), **ExperimentConfig.LEGACY)
    assert (cfg.select, cfg.threshold, cfg.nan_mode) == ("f1", "zero", "zero")


def test_markdown_single_seed_has_no_std(toy_dataset):
    res = run(ExperimentConfig(data=str(toy_dataset), models=["mlp"], epochs=2, hidden=8), "cpu", log=lambda s: None)
    assert "±" not in markdown(res)
    assert np.isfinite(res["summary"]["mlp"]["f1"]["mean"])
