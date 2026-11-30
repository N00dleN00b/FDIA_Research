"""Dynamic Hypergraph Neural Network (Jiang et al., IJCAI 2019), dense and batched, for per-bus FDIA detection.

Each layer l, per snapshot (never across the batch):

1. Dynamic hypergraph construction on the current embeddings h^l (no gradient through the selection):
     knn    : {v} + the k nearest buses to v in embedding space            (local, feature space)
     kmeans : the members of the cluster(s) whose centroid is nearest to v  (global, feature space)
     star   : {v} + v's physical neighbours                                 (grid topology; our addition)
   Each bus v gets M hyperedges ("adjacent hyperedges"), each a list of at most K member buses
   ordered by distance to v (v itself first). Missing members are masked.

2. Vertex convolution (one per hyperedge, members X_e in R^{K x d}):
     T = softmax(MLP(X_e)) in R^{K x K};  X_e' = T X_e;  z_e = Conv1d over the K member positions -> R^d
   T lets the model re-mix members (learnable transform matrix); the convolution weighs positions
   (position 0 = v itself, then nearest members first).

3. Hyperedge convolution (advisor's slide 6):  h~_v = sigma( sum_e beta_ev Q z_e ),
     beta_ev = softmax over v's hyperedges of MLP(z_e)
   Attention lets a bus down-weight unhelpful groups. Plain HGNN weighs all hyperedges equally, and
   adding non-local hyperedges hurt it on Li 14-bus (results/hgnn_li2023_summary.md).

Kept from our HGNN findings: residual update h <- h + h~, deviation readout [h, x, h - consensus,
x - mean_star(x)], MLP head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BIG = 1e9


# ----------------------------------------------------------------------------- construction
def _pairwise_dist(h, mask):
    """(B, N, N) Euclidean distances; masked (invalid) buses are infinitely far from everyone else."""
    d = torch.cdist(h, h)
    if mask is not None:
        bad = ~(mask[:, :, None] & mask[:, None, :])
        d = d.masked_fill(bad, BIG)
    N = h.shape[1]
    return d.masked_fill(torch.eye(N, dtype=torch.bool, device=h.device), -1.0)   # self first


def _nearest_members(d, allowed, K):
    """For every v: indices of the K nearest allowed buses (by d[v]), plus validity mask.

    d: (B, N, N); allowed: (B, ..., N) bool broadcastable to d's leading shape + (N,).
    Ties are broken by bus index (stable sort), so the result is deterministic.
    """
    dd = d.expand(allowed.shape) if d.shape != allowed.shape else d
    dd = dd.masked_fill(~allowed, 2 * BIG)
    order = torch.sort(dd, dim=-1, stable=True)
    K = min(K, d.shape[-1])
    idx, val = order.indices[..., :K], order.values[..., :K] < BIG
    return idx, val


def knn_edges(h, k, mask=None):
    """(B, N, 1, k+1) member indices and validity: {v} + k nearest buses in embedding space."""
    d = _pairwise_dist(h, mask)
    idx, val = _nearest_members(d, torch.ones_like(d, dtype=torch.bool), k + 1)
    return idx[:, :, None], val[:, :, None]


def star_edges(a, h, K, mask=None):
    """(B, N, 1, K) members of {v} + physical neighbours of v, ordered by embedding distance to v."""
    N = a.shape[-1]
    allowed = (a > 0) | torch.eye(N, dtype=torch.bool, device=a.device)
    d = _pairwise_dist(h, mask)
    idx, val = _nearest_members(d, allowed, K)
    return idx[:, :, None], val[:, :, None]


def kmeans(h, C, iters=10, mask=None):
    """Batched Lloyd's k-means per snapshot. Returns (assign (B, N) long, centroids (B, C, d)).

    Initialisation: farthest-point sampling starting from the bus farthest from the snapshot mean.
    It depends only on the geometry, so it is deterministic and does not depend on bus numbering
    (up to exact ties). Empty clusters keep their previous centroid. Masked buses get assign = -1.
    """
    B, N, D = h.shape
    C = min(C, N)
    valid = mask if mask is not None else torch.ones(B, N, dtype=torch.bool, device=h.device)
    vf = valid.float()
    mean = (h * vf[..., None]).sum(1) / vf.sum(1, keepdim=True).clamp_min(1)
    dist0 = ((h - mean[:, None]) ** 2).sum(-1).masked_fill(~valid, -1.0)
    first = dist0.argmax(1)
    cent = [h[torch.arange(B), first]]
    mind = ((h - cent[0][:, None]) ** 2).sum(-1).masked_fill(~valid, -1.0)
    for _ in range(1, C):
        nxt = mind.argmax(1)
        cent.append(h[torch.arange(B), nxt])
        mind = torch.minimum(mind, ((h - cent[-1][:, None]) ** 2).sum(-1).masked_fill(~valid, -1.0))
    cent = torch.stack(cent, 1)                                           # (B, C, D)
    for _ in range(iters):
        assign = torch.cdist(h, cent).argmin(-1)                          # (B, N)
        onehot = F.one_hot(assign, C).float() * vf[..., None]             # (B, N, C)
        cnt = onehot.sum(1)                                               # (B, C)
        new = onehot.transpose(1, 2) @ h / cnt.clamp_min(1)[..., None]
        cent = torch.where(cnt[..., None] > 0, new, cent)
    assign = torch.cdist(h, cent).argmin(-1).masked_fill(~valid, -1)
    return assign, cent


def kmeans_edges(h, C, S, K, iters=10, mask=None):
    """(B, N, S, K): for each v, the S clusters with the nearest centroids; members = the K buses of
    that cluster nearest to v (v's own cluster always contains v, listed first)."""
    assign, cent = kmeans(h, C, iters, mask)
    S = min(S, cent.shape[1])
    near = torch.argsort(torch.cdist(h, cent), dim=-1, stable=True)[..., :S]        # (B, N, S) cluster ids
    allowed = assign[:, None, None, :] == near[..., None]                 # (B, N, S, N)
    d = _pairwise_dist(h, mask)[:, :, None, :]                            # (B, N, 1, N)
    return _nearest_members(d, allowed, K)


# ----------------------------------------------------------------------------- convolutions
class VertexConv(nn.Module):
    """Hyperedge members (.., K, d) -> hyperedge embedding (.., d_out). Masked members are ignored."""
    def __init__(self, d, d_out, K):
        super().__init__()
        self.K = K
        self.trans = nn.Linear(d, K)                                      # row k of T from member k
        self.conv = nn.Conv1d(K, 1, kernel_size=1)                        # weighs the K positions
        self.proj = nn.Linear(d, d_out)

    def forward(self, Xe, val):
        lead, (K, d) = Xe.shape[:-2], Xe.shape[-2:]
        Xe = Xe * val[..., None]
        logits = self.trans(Xe)[..., :K]                                  # (.., K, K): T[k, j]
        logits = logits.masked_fill(~val[..., None, :], -BIG)             # never mix in a masked member
        T = torch.softmax(logits, -1) * val[..., None]                    # masked rows -> 0
        Xt = T @ Xe                                                       # (.., K, d)
        if K < self.K:                                                    # fewer members than the conv expects
            Xt = F.pad(Xt, (0, 0, 0, self.K - K))
        z = self.conv(Xt.reshape(-1, self.K, d)).reshape(*lead, d)
        return self.proj(z)


class EdgeConv(nn.Module):
    """Attention over a bus's adjacent hyperedges: z (B, N, M, d) -> (B, N, d), beta (B, N, M)."""
    def __init__(self, d, hidden):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.Q = nn.Linear(d, d)

    def forward(self, z, emask):
        logit = self.att(z).squeeze(-1).masked_fill(~emask, -BIG)
        beta = torch.softmax(logit, -1)
        return (beta[..., None] * self.Q(z)).sum(-2), beta


# ----------------------------------------------------------------------------- model
class DHGNN(nn.Module):
    """See module docstring.

    edges    : any of "knn", "kmeans", "star" (default all three)
    k        : kNN neighbours (hyperedge size k+1)
    clusters : k-means clusters per snapshot (capped at N); S = clusters adjacent to each bus
    K        : max members per hyperedge for the vertex convolution (stars and clusters are truncated
               to the K members nearest to v; default fits 118-bus stars: max degree 9 + v)
    dynamic  : rebuild hyperedges at every layer from h (True, DHGNN) or once from the input x (False)
    edge_att : attention over hyperedges (True) or plain mean (False; ablation)
    vertex   : "conv" (T + 1-D conv) or "mean" (member average; ablation)
    """
    def __init__(self, in_dim, hidden=64, layers=2, dropout=0.2, edges=("knn", "kmeans", "star"),
                 k=4, clusters=8, S=1, K=10, kmeans_iters=10, dynamic=True, edge_att=True, vertex="conv"):
        super().__init__()
        assert set(edges) <= {"knn", "kmeans", "star"} and edges, edges
        assert vertex in ("conv", "mean"), vertex
        self.edges, self.k, self.C, self.S, self.K = tuple(edges), k, clusters, S, K
        self.iters, self.dynamic, self.edge_att, self.vertex, self.dropout = kmeans_iters, dynamic, edge_att, vertex, dropout
        self.inp = nn.Linear(in_dim, hidden)
        self.vconv = nn.ModuleList(VertexConv(hidden, hidden, K) for _ in range(layers)) if vertex == "conv" else None
        self.vproj = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers)) if vertex == "mean" else None
        self.econv = nn.ModuleList(EdgeConv(hidden, hidden) for _ in range(layers))
        self.out = nn.Sequential(nn.Linear(2 * hidden + 2 * in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    @torch.no_grad()
    def hyperedges(self, h, a, mask):
        """(idx (B, N, M, K), val (B, N, M, K)) for the configured sources, padded to K members."""
        parts = []
        if "knn" in self.edges:
            parts.append(knn_edges(h, self.k, mask))
        if "kmeans" in self.edges:
            parts.append(kmeans_edges(h, self.C, self.S, self.K, self.iters, mask))
        if "star" in self.edges:
            parts.append(star_edges(a, h, self.K, mask))
        K = self.K
        out_i, out_v = [], []
        for i, v in parts:
            i, v = i[..., :K], v[..., :K]
            if i.shape[-1] < K:
                pad = K - i.shape[-1]
                i = F.pad(i, (0, pad)); v = F.pad(v, (0, pad), value=False)
            out_i.append(i); out_v.append(v)
        return torch.cat(out_i, 2), torch.cat(out_v, 2)

    def forward(self, g):
        x, a, mask = g.x, g.a, g.mask
        B, N, _ = x.shape
        h = F.relu(self.inp(x))
        if not self.dynamic:
            idx, val = self.hyperedges(x, a, mask)
        for l in range(len(self.econv)):
            if self.dynamic:
                idx, val = self.hyperedges(h, a, mask)
            M = idx.shape[2]
            Xe = h[torch.arange(B, device=h.device)[:, None, None, None], idx]   # (B, N, M, K, d)
            if self.vertex == "conv":
                z = self.vconv[l](Xe, val)
            else:
                z = self.vproj[l]((Xe * val[..., None]).sum(-2) / val.sum(-1, keepdim=True).clamp_min(1))
            emask = val.any(-1)                                                  # (B, N, M)
            if self.edge_att:
                agg, _ = self.econv[l](z, emask)
            else:
                w = emask.float() / emask.float().sum(-1, keepdim=True).clamp_min(1)
                agg = (w[..., None] * self.econv[l].Q(z)).sum(-2)
            h = h + F.dropout(F.relu(agg), self.dropout, self.training)
        # deviation readout: h vs the last layer's consensus, x vs the mean of its physical star
        star = (a > 0) | torch.eye(N, dtype=torch.bool, device=x.device)
        sf = (star & mask[:, None, :]).float()
        x_star = sf @ x / sf.sum(-1, keepdim=True).clamp_min(1)
        feats = [h, x, h - agg, x - x_star]
        return self.out(torch.cat(feats, -1)).squeeze(-1)
