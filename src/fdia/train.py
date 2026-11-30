"""Data preparation and the training loop shared by all models."""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .batch import GraphData
from .metrics import best_threshold, node_metrics
from .models import build


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def prepare(path, split="random", seed=0, adj_weighting="log", frac=(0.7, 0.15, 0.15), norm="global",
            nan_mode="mask"):
    """Load, split, normalize -> GraphData.

    nan_mode : 'mask' (default) - islanded buses (NaN V/theta) are left out of the scaling
               statistics, set to the training mean after scaling, and flagged by an extra
               0/1 input feature. The extra feature is only added when the file has NaNs, so
               NaN-free datasets (e.g. Li et al. 14-bus) are unchanged.
               'zero' - original behaviour: NaN -> 0 before scaling.
    """
    X, A, Y = D.load_npz(path)
    nan_rows = np.isnan(X).any(-1)
    tr, va, te = D.make_splits(A, split, seed, frac)
    if nan_mode == "zero":
        X, _ = D.clean(X)
        mean, std = D.feature_stats(X, tr, norm)
        Xn = D.normalize_features(X, mean, std)
    elif nan_mode == "mask":
        mean, std = D.feature_stats(X, tr, norm)                      # NaN-aware
        Xn = np.nan_to_num(D.normalize_features(X, mean, std), nan=0.0)
        if nan_rows.any():
            Xn = np.concatenate([Xn, nan_rows[..., None].astype(np.float32)], -1)
    else:
        raise ValueError(nan_mode)
    table, ids = D.topology_table(A)
    return GraphData(X=Xn, Y=Y, topo_id=ids, A_table=table, Ahat_table=D.normalize_adjacency(table, adj_weighting),
                     node_mask=~nan_rows, splits=(tr, va, te), n_nan=int(nan_rows.sum()),
                     meta={"path": str(path), "split": split, "seed": seed, "norm": norm, "nan_mode": nan_mode,
                           "adj_weighting": adj_weighting, "frac": tuple(frac)})


@torch.no_grad()
def predict(model, data, idx, device="cpu", bs=256):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        out.append(model(data.batch(idx[i:i + bs], device)).cpu().numpy())
    return np.concatenate(out)


def _val_score(m, select):
    v = m["pr_auc"] if select == "pr_auc" else m["f1"]
    return -1.0 if v != v else v                                           # NaN -> worst


def fit(model_name, data, epochs=100, lr=1e-3, bs=64, patience=15, seed=0, device="cpu", verbose=True,
        select="pr_auc", threshold="val", **model_kw):
    """Train with early stopping, then evaluate on test.

    select    : validation metric for early stopping / checkpoint choice.
                'pr_auc' (default, threshold-free) or 'f1' (F1 at logit 0; original behaviour).
    threshold : 'val' (default) - decision threshold that maximizes validation F1, applied to test.
                'zero' - logit 0 (original behaviour). With pos_weight ~100 this flags far too many
                buses: every clean snapshot raised an alarm in the first 118-bus runs.
    """
    set_seed(seed)
    Y = data.Y
    tr, va, te = data.splits
    model = build(model_name, data.in_dim, n_nodes=data.n_nodes, **model_kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    pos = Y[tr].mean()
    pos_weight = torch.tensor((1 - pos) / max(pos, 1e-6), device=device)

    best, best_state, wait, history = -2.0, None, 0, []
    t0 = time.time()
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train(); perm = rng.permutation(tr); losses = []
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(model(data.batch(b, device)), data.labels(b, device),
                                                      pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        val = node_metrics(predict(model, data, va, device), Y[va])
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "val_f1": val["f1"],
                        "val_auc": val["roc_auc"], "val_pr_auc": val["pr_auc"]})
        score = _val_score(val, select)
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if verbose and ep % 10 == 0:
            print(f"  [{model_name}] epoch {ep:3d}  loss {np.mean(losses):.4f}  val F1@0 {val['f1']:.3f}  "
                  f"val AUC {val['roc_auc']:.3f}  val PR-AUC {val['pr_auc']:.3f}", flush=True)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    if threshold == "val":
        thr = best_threshold(predict(model, data, va, device), Y[va])
    elif threshold == "zero":
        thr = 0.0
    else:
        raise ValueError(threshold)
    test = node_metrics(predict(model, data, te, device), Y[te], threshold=thr)
    test["epochs_run"] = ep + 1
    test["train_seconds"] = round(time.time() - t0, 1)
    test["params"] = sum(p.numel() for p in model.parameters())
    return model, test, history
