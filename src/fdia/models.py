"""Detectors. Every model's forward() takes a GraphBatch (fdia.batch) and returns per-node logits (B, N).

Pairwise-graph models subclass DenseGraphModel and implement score(x, a_hat), where
x: (B, N, F) features and a_hat: (B, N, N) normalized adjacency.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hypergraph as HG
from .affinity import AffinityHGNN
from .dhgnn import DHGNN


class DenseGraphModel(nn.Module):
    """Base for models that only need node features and the normalized adjacency."""
    def forward(self, g):
        return self.score(g.x, g.a_hat)


class LocationPrior(nn.Module):
    """Measurement-free baseline: one learned logit per bus = how often that bus is attacked.

    Any model that does not clearly beat this has learned *where* attacks happen, not how to
    see them (it beat every model on the 118-bus data, results/phase1_findings.md).
    """
    needs_n_nodes = True

    def __init__(self, in_dim, n_nodes, **_unused):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(n_nodes))

    def forward(self, g):
        return self.bias.expand(g.x.shape[0], -1)


class MLP(DenseGraphModel):
    """Topology-blind baseline: each bus classified from its own 4 features only."""
    def __init__(self, in_dim, hidden=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def score(self, x, a):
        return self.net(x).squeeze(-1)


class CNN(DenseGraphModel):
    """Topology-blind 1-D CNN over the bus axis (the 'data-driven CNN' baseline in Li et al. 2023).
    Ignores the adjacency matrix: buses are treated as a fixed-order sequence."""
    def __init__(self, in_dim, hidden=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(in_dim, hidden, 3, padding=1), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
                                 nn.Conv1d(hidden, 1, 1))

    def score(self, x, a):
        return self.net(x.transpose(1, 2)).squeeze(1)


class GCN(DenseGraphModel):
    """Kipf & Welling (ICLR 2017): H' = sigma(A_hat H W). a must already be renormalized."""
    def __init__(self, in_dim, hidden=64, layers=3, dropout=0.2):
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.lins = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.out = nn.Linear(hidden + in_dim, 1)   # skip from raw features keeps the bus's own reading
        self.dropout = dropout

    def score(self, x, a):
        h = x
        for lin in self.lins:
            h = F.dropout(F.relu(a @ lin(h)), self.dropout, self.training)
        return self.out(torch.cat([h, x], -1)).squeeze(-1)


class GGNNLayer(nn.Module):
    """Li et al. (2023) Eqs. 7-11: neighbour message a_i = sum_j A_ij W h_j + b, then GRU update."""
    def __init__(self, hidden, steps=3):
        super().__init__()
        self.msg = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.steps = steps

    def forward(self, h, a):
        B, N, H = h.shape
        for _ in range(self.steps):
            m = a @ self.msg(h)
            h = self.gru(m.reshape(B * N, H), h.reshape(B * N, H)).reshape(B, N, H)
        return h


class GATLayer(nn.Module):
    """Li et al. (2023) Eqs. 12-13 (Velickovic et al. attention), restricted to graph neighbours."""
    def __init__(self, in_dim, out_dim, heads=1):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, out_dim) * 0.1)
        self.heads, self.out_dim = heads, out_dim

    def forward(self, h, a):
        B, N, _ = h.shape
        Wh = self.W(h).view(B, N, self.heads, self.out_dim)
        e = (Wh * self.a_dst).sum(-1).unsqueeze(2) + (Wh * self.a_src).sum(-1).unsqueeze(1)  # B,N,N,K
        e = F.leaky_relu(e, 0.2).masked_fill(~(a > 0).unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(e, dim=2)
        return torch.einsum("bijk,bjkf->bikf", alpha, Wh).mean(2)   # average heads (Eq. 13)


class GGNN(DenseGraphModel):
    """GGNN without attention (Li et al. ablation)."""
    def __init__(self, in_dim, hidden=64, steps=3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.ggnn = GGNNLayer(hidden, steps)
        self.out = nn.Linear(hidden, 1)

    def score(self, x, a):
        return self.out(F.leaky_relu(self.ggnn(self.inp(x), a))).squeeze(-1)


class GGNN_GAT(DenseGraphModel):
    """Li et al. (2023) detector: GGNN -> LeakyReLU -> GAT -> LeakyReLU -> Dense (Eqs. 16-18)."""
    def __init__(self, in_dim, hidden=64, steps=3, heads=1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.ggnn = GGNNLayer(hidden, steps)
        self.gat = GATLayer(hidden, hidden, heads)
        self.out = nn.Linear(hidden, 1)

    def score(self, x, a):
        h = F.leaky_relu(self.ggnn(self.inp(x), a))
        h = F.leaky_relu(self.gat(h, a))
        return self.out(h).squeeze(-1)


class HGNN(nn.Module):
    """Hypergraph neural network (Feng et al., AAAI 2019) with a deviation readout.

    Layers: h <- h + relu(G h Theta), G = Dv^-1/2 H W De^-1 H^T Dv^-1/2 (fdia.hypergraph.operator),
    on a static hypergraph built per snapshot (default: 1-hop stars; multi-modal H = [H_star1 | H_star2 |
    H_knn] via `edges`).

    Defaults were chosen on Li 14-bus single_topo, seed 0 (2026-11-29): residual 0.88 -> 0.956 ROC-AUC,
    MLP head 0.72 -> 0.85; adding star2 + kNN hyperedges lowered it (0.917). Confirm on other seeds and
    scenarios before reporting (configs/hgnn_li2023_*.json).

    Readout: [h, x, h - consensus(h), x - consensus(x)] -> logit, where consensus(v) = mean over
    v's hyperedges of the hyperedge's mean member. HGNN's operator is a strong low-pass filter;
    an attacked bus is the member that *disagrees* with its group, so the readout keeps the bus's
    own signal and that disagreement explicitly (docs/HYPERGRAPH_PLAN.md, section 1.4).

    edges : any of "star1", "star2", "wstar1", "knn" (hyperedge sources, concatenated);
            wstar1 = 1-hop star with admittance-weighted membership (fdia.hypergraph.weighted_star)
    k     : neighbours per kNN hyperedge (feature space, per snapshot)
    readout : "deviation" (default) or "plain" ([h, x] only; ablation)
    head    : "mlp" (default; Linear-ReLU-Linear) or "linear" (single layer, like our GCN; ablation).
              With a linear head the bus's own readings and its disagreement with its group reach
              the output only linearly, and the model underfits (it fell below a plain MLP on Li 14-bus).
    residual: if True, project the input to `hidden` first and use h <- h + relu(G h Theta), so each bus
              keeps its own state across layers (as GGNN's GRU does).
    """
    def __init__(self, in_dim, hidden=64, layers=2, dropout=0.2, edges=("star1",), k=4,
                 readout="deviation", head="mlp", residual=True):
        super().__init__()
        assert set(edges) <= {"star1", "star2", "wstar1", "knn"} and edges, edges
        assert readout in ("deviation", "plain") and head in ("mlp", "linear"), (readout, head)
        self.residual = residual
        self.inp = nn.Linear(in_dim, hidden) if residual else None
        dims = [hidden if residual else in_dim] + [hidden] * layers
        self.lins = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.edges, self.k, self.readout, self.dropout = tuple(edges), k, readout, dropout
        width = hidden + in_dim + (hidden + in_dim if readout == "deviation" else 0)
        self.out = (nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
                    if head == "mlp" else nn.Linear(width, 1))

    def hypergraph(self, g):
        parts = {"star1": lambda: HG.star(g.a, 1), "star2": lambda: HG.star(g.a, 2),
                 "wstar1": lambda: HG.weighted_star(g.a),
                 "knn": lambda: HG.knn(g.x, self.k, g.mask)}
        return torch.cat([parts[e]() for e in self.edges], -1)

    def forward(self, g):
        x = g.x
        H = self.hypergraph(g)
        G = HG.operator(H)
        h = F.relu(self.inp(x)) if self.residual else x
        for lin in self.lins:
            upd = F.dropout(F.relu(G @ lin(h)), self.dropout, self.training)
            h = h + upd if self.residual else upd
        feats = [h, x]
        if self.readout == "deviation":
            for f in (h, x):
                feats.append(f - HG.vertex_mean_of_edges(H, HG.edge_mean(H, f)))
        return self.out(torch.cat(feats, -1)).squeeze(-1)


MODELS = {"prior": LocationPrior, "mlp": MLP, "cnn": CNN, "gcn": GCN, "ggnn": GGNN, "ggnn_gat": GGNN_GAT, "hgnn": HGNN,
          "dhgnn": DHGNN, "affinity": AffinityHGNN}


def build(name, in_dim, n_nodes=None, **kw):
    """name may carry a variant label after '@' (e.g. 'hgnn@star1'): the class is MODELS['hgnn'] and the
    variant's settings come from the experiment config's model_kw['hgnn@star1']."""
    cls = MODELS[name.split("@")[0]]
    if getattr(cls, "needs_n_nodes", False):
        if n_nodes is None:
            raise ValueError(f"model '{name}' needs n_nodes")
        kw["n_nodes"] = n_nodes
    return cls(in_dim, **kw)
