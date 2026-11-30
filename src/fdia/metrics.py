"""Metrics for imbalanced per-bus detection (~1% positives): accuracy alone is misleading."""
import numpy as np


def node_metrics(scores, y, threshold=0.0):
    """scores: logits (S, N); y: labels (S, N). Positive = attacked bus.

    threshold: decision threshold on the scores. Choose it on validation data with
    `best_threshold` and apply the same value to test; never tune it on test.
    NaN scores (e.g. masked buses in a baseline) are excluded everywhere.
    """
    scores = np.asarray(scores, float); y = np.asarray(y)
    valid = ~np.isnan(scores)
    pred = np.where(valid, scores > threshold, False).astype(int)
    v = valid
    tp = int(((pred == 1) & (y == 1) & v).sum()); tn = int(((pred == 0) & (y == 0) & v).sum())
    fp = int(((pred == 1) & (y == 0) & v).sum()); fn = int(((pred == 0) & (y == 1) & v).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    out = {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "MAR": fn / max(tp + fn, 1),          # missed-alarm rate (Li et al.)
        "FAR": fp / max(fp + tn, 1),          # false-alarm rate
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    # Snapshot level: "was anything in this sample attacked?"
    s_pred = pred.max(1); s_true = y.max(1)
    out["sample_accuracy"] = float((s_pred == s_true).mean())
    out["sample_detection_rate"] = float(s_pred[s_true == 1].mean()) if (s_true == 1).any() else float("nan")
    out["sample_false_alarm_rate"] = float(s_pred[s_true == 0].mean()) if (s_true == 0).any() else float("nan")
    s, t = scores[valid], y[valid]
    out["roc_auc"] = roc_auc(s, t)
    out["pr_auc"] = average_precision(s, t)
    out["top1_localization"] = top1_localization(scores, y)
    return out


def _average_ranks(x):
    """1-based ranks; tied values share their average rank (as scipy.stats.rankdata)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    # start index of each run of equal values
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    ends = np.r_[starts[1:], len(xs)]
    avg = (starts + ends + 1) / 2.0                     # mean of ranks starts+1 .. ends
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def roc_auc(scores, y):
    """Threshold-free ranking quality (Mann-Whitney U), tie-aware. 0.5 = random."""
    scores = np.asarray(scores, float).ravel(); y = np.asarray(y).ravel()
    n_pos = int((y == 1).sum()); n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(scores)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, y):
    """Area under the precision-recall curve (step-wise, as sklearn's average_precision_score).

    Better than ROC-AUC when positives are rare: random scoring gives ~the positive rate
    (~0.01 on the 118-bus data), not 0.5.
    """
    scores = np.asarray(scores, float).ravel(); y = np.asarray(y).ravel()
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]             # last index of each group of tied scores
    tp = np.cumsum(t == 1)[last]; fp = np.cumsum(t == 0)[last]
    precision = tp / (tp + fp); recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def best_threshold(scores, y, criterion="f1"):
    """Threshold that maximizes F1 on (validation) data. Returns a float usable with node_metrics.

    Candidates are midpoints between consecutive distinct scores, so the result does not sit
    exactly on a training-set score.
    """
    if criterion != "f1":
        raise ValueError(criterion)
    scores = np.asarray(scores, float).ravel(); y = np.asarray(y).ravel()
    keep = ~np.isnan(scores); scores, y = scores[keep], y[keep]
    n_pos = int((y == 1).sum())
    if n_pos == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    s, t = scores[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(t == 1)[last]; fp = np.cumsum(t == 0)[last]
    f1 = 2 * tp / (tp + fp + n_pos)                 # predict positive for scores >= s_k
    k = int(np.argmax(f1))
    s_groups = s[last]
    nxt = s_groups[k + 1] if k + 1 < len(s_groups) else s_groups[k] - 1.0
    return float((s_groups[k] + nxt) / 2)           # strictly between s_k and the next lower score


def top1_localization(scores, y):
    """Of attacked snapshots, fraction where the highest-scoring bus is truly attacked."""
    scores = np.asarray(scores, float); y = np.asarray(y)
    att = y.max(1) == 1
    if not att.any():
        return float("nan")
    s = np.where(np.isnan(scores[att]), -np.inf, scores[att])
    top = s.argmax(1)
    return float(y[att][np.arange(att.sum()), top].mean())
