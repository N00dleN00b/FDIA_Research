import numpy as np
from fdia.metrics import average_precision, best_threshold, node_metrics, roc_auc, top1_localization


def test_perfect_prediction():
    y = np.array([[0, 1, 0], [0, 0, 0]])
    m = node_metrics(np.where(y == 1, 5.0, -5.0), y)
    assert m["f1"] == 1 and m["MAR"] == 0 and m["FAR"] == 0 and m["roc_auc"] == 1 and m["pr_auc"] == 1


def test_all_normal_has_high_accuracy_but_zero_f1():
    """The reason we never report accuracy alone."""
    y = np.zeros((10, 100), int); y[:, 0] = 1
    m = node_metrics(np.full(y.shape, -1.0), y)
    assert m["accuracy"] == 0.99 and m["f1"] == 0 and m["MAR"] == 1


def test_auc_constant_scores_is_one_half():
    """Ties must share ranks: a model that outputs a constant carries no information."""
    y = np.array([0, 1, 0, 1, 0, 0])
    assert roc_auc(np.zeros(6), y) == 0.5
    y = np.array([1, 1, 1, 0, 0, 0])                         # positives first: ordinal ranks gave 0.0 or 1.0 here
    assert roc_auc(np.ones(6), y) == 0.5


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(0)
    s = rng.integers(0, 5, 200).astype(float); y = rng.integers(0, 2, 200)
    pos, neg = s[y == 1], s[y == 0]
    pairwise = ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))
    assert np.isclose(roc_auc(s, y), pairwise)


def test_average_precision_known_values():
    # ranking: pos, neg, pos -> precisions at the two positives 1 and 2/3 -> AP = (1 + 2/3) / 2
    assert np.isclose(average_precision(np.array([3.0, 2.0, 1.0]), np.array([1, 0, 1])), (1 + 2 / 3) / 2)
    # random scores: AP ~ positive rate, far from ROC-AUC's 0.5
    rng = np.random.default_rng(1)
    y = (rng.random(200_000) < 0.01).astype(int)
    assert abs(average_precision(rng.random(200_000), y) - 0.01) < 0.005


def test_best_threshold_separates_and_transfers():
    s = np.array([[-3.0, 2.0, -1.0], [0.5, -2.0, 4.0]]); y = np.array([[0, 1, 0], [0, 0, 1]])
    t = best_threshold(s, y)
    assert 0.5 < t < 2.0                                     # strictly between the top negative and lowest positive
    assert node_metrics(s, y, t)["f1"] == 1.0


def test_best_threshold_beats_logit_zero_when_scores_are_shifted():
    """A model trained with pos_weight ~100 outputs inflated logits; the val threshold corrects it."""
    rng = np.random.default_rng(0)
    y = (rng.random((500, 50)) < 0.01).astype(int)
    s = rng.normal(size=y.shape) + 4 * y + 3.0               # everything shifted up by +3
    assert node_metrics(s, y, best_threshold(s, y))["f1"] > node_metrics(s, y, 0.0)["f1"] + 0.3


def test_nan_scores_are_excluded():
    y = np.array([[1, 0, 0]]); s = np.array([[2.0, np.nan, -1.0]])
    m = node_metrics(s, y)
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == 2 and m["roc_auc"] == 1.0


def test_top1_localization():
    y = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    s = np.array([[0.1, 0.9, 0.2], [0.1, 0.9, 0.2], [5.0, 0, 0]])   # right, wrong, (clean: ignored)
    assert top1_localization(s, y) == 0.5
