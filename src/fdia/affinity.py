"""Advisor's learned-affinity hypergraph model (slides 5-6), dense and batched.

Each layer l, per snapshot:

1. Pairwise affinity (slide 5), over a candidate set N(i):
       S_ij = softmax_{j in N(i)}  act( a^T [W1 h_i || W2 h_j] )            form="gat"   (as on the slide)
       S_ij = softmax_{j in N(i)}  a^T act( W1 h_i + W2 h_j )               form="gatv2" (Brody et al. 2022)
   Caution, form="gat": a^T [W1 h_i || W2 h_j] = u_i + v_j, and act/softmax are monotone, so for a fixed
   i the ranking of j depends on v_j only. With N(i) = all buses every bus picks the SAME top-k
   members ("static attention"). GATv2 puts the nonlinearity before `a`, so rankings can differ per bus.
   tests/test_affinity.py demonstrates both.

2. Hyperedges: for each bus v, e_v = {v} + its top-k buses by S_v. (plus, optionally, the physical
   1-hop star of v). Membership is SOFT: member j of e_v has weight S_vj (v itself weight 1). With
   hard 0/1 membership the top-k selection passes no gradient and a, W1, W2 never learn.

3. Hyperedge embedding z_e = weighted mean of member features (vertex aggregation), then for each
   bus u the slide-6 update over the hyperedges containing u:
       h~_u = sigma( sum_{e: u in e} beta_eu Q z_e ),  beta = softmax over those e of MLP(z_e)

Kept from our HGNN/DHGNN findings: residual update, deviation readout, MLP head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BIG = 1e9


def candidate_mask(a, mask, neighborhood):
    """(B, N, N) bool: which j may enter bus i's affinity softmax (never i itself)."""
    B, N, _ = a.shape
    eye = torch.eye(N, dtype=torch.bool, device=a.device)
    if neighborhood == "all":
        cand = torch.ones(B, N, N, dtype=torch.bool, device=a.device)
    elif neighborhood in ("physical", "khop3"):
        step = ((a > 0) | eye).float()
        reach = step
        if neighborhood == "khop3":
            reach = ((reach @ step @ step) > 0).float()
        cand = reach > 0
    else:
        raise ValueError(neighborhood)
    return cand & ~eye & mask[:, None, :] & mask[:, :, None]


class Affinity(nn.Module):
    """S (B, N, N): row-softmax of learned pairwise scores over each bus's candidate set."""
    def __init__(self, d, d_att=16, form="gat", act="relu"):
        super().__init__()
        assert form in ("gat", "gatv2") and act in ("relu", "leaky"), (form, act)
        self.W1, self.W2 = nn.Linear(d, d_att, bias=False), nn.Linear(d, d_att, bias=False)
        self.form, self.act = form, act
        if form == "gat":
            self.a1, self.a2 = nn.Linear(d_att, 1, bias=False), nn.Linear(d_att, 1, bias=False)
        else:
            self.a = nn.Linear(d_att, 1, bias=False)

    def _act(self, x):
        return F.relu(x) if self.act == "relu" else F.leaky_relu(x, 0.2)

    def scores(self, h):
        p, q = self.W1(h), self.W2(h)                                         # (B, N, d_att)
        if self.form == "gat":                                                # a^T [W1 h_i || W2 h_j] = u_i + v_j
            return self._act(self.a1(p) + self.a2(q).transpose(1, 2))         # (B, N, N)
        return self.a(self._act(p[:, :, None] + q[:, None, :])).squeeze(-1)

    def forward(self, h, cand):
        e = self.scores(h).masked_fill(~cand, -BIG)
        S = torch.softmax(e, -1) * cand.any(-1, keepdim=True)                 # rows with no candidates -> 0
        return S


def affinity_hyperedges(S, k, soft=True):
    """(B, N, N) incidence, column v = hyperedge e_v: H[u, v] = weight of bus u in e_v.

    e_v = {v} (weight 1) + top-k buses by S[v] (weight S[v, u] if soft, else 1). Candidates with
    S = 0 (outside N(v)) are never selected.
    """
    B, N, _ = S.shape
    k = min(k, N - 1)
    top = torch.topk(S, k, dim=-1)
    sel = torch.zeros_like(S).scatter(-1, top.indices, 1.0)
    sel = sel * (S > 0).float()                                               # drop picks outside N(v)
    w = S * sel if soft else sel                                              # soft: gradient flows to S
    eye = torch.eye(N, device=S.device)
    return (w + eye).transpose(1, 2)                                          # H[u, v] = weight of u in e_v


class AffinityLayer(nn.Module):
    def __init__(self, d, d_att, k, form, act, neighborhood, soft, use_star):
        super().__init__()
        self.aff = Affinity(d, d_att, form, act)
        self.k, self.neighborhood, self.soft, self.use_star = k, neighborhood, soft, use_star
        self.att = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.Q = nn.Linear(d, d)
        self.last_S = None                                                    # for figures (affinity heatmaps)

    def forward(self, h, a, mask):
        B, N, _ = h.shape
        cand = candidate_mask(a, mask, self.neighborhood)
        S = self.aff(h, cand)
        self.last_S = S.detach()
        H = affinity_hyperedges(S, self.k, self.soft)                         # (B, N, N)
        if self.use_star:
            eye = torch.eye(N, dtype=torch.bool, device=h.device)
            star = (((a > 0) | eye) & mask[:, None, :] & mask[:, :, None]) | eye
            H = torch.cat([H, star.float().transpose(1, 2)], -1)              # (B, N, 2N)
        z = H.transpose(1, 2) @ h / H.sum(1).clamp_min(1e-6)[..., None]       # hyperedge embeddings (B, E, d)
        logit = self.att(z).squeeze(-1)                                       # (B, E)
        inc = H > 0                                                           # (B, N, E): u in e
        beta = torch.softmax(logit[:, None, :].masked_fill(~inc, -BIG), -1)   # over hyperedges containing u
        return beta @ self.Q(z)                                               # (B, N, d)


class AffinityHGNN(nn.Module):
    """Advisor's model. Settings (all switchable for ablations):
    neighborhood : N(i) = "physical" (1-hop), "khop3" (3 hops) or "all" (every bus)
    form, act    : "gat" + "relu" = slide 5 as written; "gatv2" / "leaky" = alternatives
    soft         : soft membership weights (True) or hard 0/1 (False; affinity then gets no gradient)
    use_star     : also include each bus's physical 1-hop star as a hyperedge
    """
    def __init__(self, in_dim, hidden=64, layers=2, dropout=0.2, k=4, d_att=16, form="gat", act="relu",
                 neighborhood="physical", soft=True, use_star=True):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList(AffinityLayer(hidden, d_att, k, form, act, neighborhood, soft, use_star)
                                    for _ in range(layers))
        self.dropout = dropout
        self.out = nn.Sequential(nn.Linear(2 * hidden + 2 * in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, g):
        x, a, mask = g.x, g.a, g.mask
        N = x.shape[1]
        h = F.relu(self.inp(x))
        for layer in self.layers:
            agg = layer(h, a, mask)
            h = h + F.dropout(F.relu(agg), self.dropout, self.training)
        star = (a > 0) | torch.eye(N, dtype=torch.bool, device=x.device)
        sf = (star & mask[:, None, :]).float()
        x_star = sf @ x / sf.sum(-1, keepdim=True).clamp_min(1)
        return self.out(torch.cat([h, x, h - agg, x - x_star], -1)).squeeze(-1)
