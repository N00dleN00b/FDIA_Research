"""Hypergraph construction and the HGNN propagation operator (dense, batched).

A hypergraph on N buses is an incidence matrix H (B, N, E): H[b, v, e] = 1 if bus v belongs to
hyperedge e. Unlike a graph edge, a hyperedge can hold any number of buses, so a group of buses
that behave together (a bus and its neighbours, or buses with similar readings anywhere on the
grid) is one object (advisor's slides 3-4).

HGNN (Feng et al., AAAI 2019), K=1 truncated Chebyshev approximation of spectral hypergraph
convolution:
    X' = sigma( G X Theta ),   G = Dv^-1/2 H W De^-1 H^T Dv^-1/2
with W = diag(hyperedge weights w), De = diag(hyperedge sizes), Dv = diag(H w) (vertex degrees).
Message flow: bus -> hyperedge (average of members) -> bus (weighted sum over its hyperedges).

Hyperedge sources (docs/HYPERGRAPH_PLAN.md, section 2.1):
    star(a, hops=1) : {v} + buses within `hops` of v. hops=1 is the KCL group that determines P_v,
                      and the professor's attack footprint (centre bus + neighbours); hops=2 is
                      the footprint of a stealthy a = Hc attack (Li et al. 2023, Sec. 2.8).
    knn(x, k)       : {v} + the k buses with the most similar features, wherever they are on the grid.
Every builder puts v in its own hyperedge, so every bus (even an islanded one) has degree >= 1.
"""
import torch


def star(a, hops=1):
    """(B, N, N) incidence: column v = {v} + buses within `hops` of v in the graph a (a > 0 = edge)."""
    N = a.shape[-1]
    step = ((a > 0) | torch.eye(N, dtype=torch.bool, device=a.device)).float()
    reach = step
    for _ in range(hops - 1):
        reach = ((reach @ step) > 0).float()
    return reach.transpose(-1, -2).contiguous()        # symmetric anyway; H[u, v] = u in star(v)


def weighted_star(a):
    """1-hop star incidence with admittance-weighted membership: H[u, v] = 1 for u = v and
    log(1 + a_uv) / mean(log(1 + a) over lines) for neighbours u of v.

    A bus's injection is P_v = sum_u B_vu (theta_v - theta_u): which neighbour matters how much is set
    by line admittance. 0/1 stars cannot express that; weighted membership can (generalized incidence).
    """
    w = torch.log1p(a.clamp_min(0))
    scale = w.sum((-1, -2)) / (a > 0).sum((-1, -2)).clamp_min(1)       # mean over existing lines, per sample
    w = w / scale.clamp_min(1e-12)[:, None, None]
    return (w + torch.eye(a.shape[-1], device=a.device)).transpose(-1, -2).contiguous()


def knn(x, k, mask=None):
    """(B, N, N) incidence: column v = {v} + its k nearest buses by Euclidean distance on x (B, N, F).

    Masked-out buses (mask False, e.g. islanded) are never chosen as neighbours of other buses but
    still get their own column. Ties are broken by bus index, so the result is deterministic.
    Computed per snapshot: buses of different snapshots never share a hyperedge.
    """
    B, N, _ = x.shape
    k = min(k, N - 1)
    with torch.no_grad():
        d = torch.cdist(x, x)                                           # (B, N, N)
        if mask is not None:
            d = d.masked_fill(~mask[:, None, :], float("inf"))
        eye = torch.eye(N, dtype=torch.bool, device=x.device)
        d = d.masked_fill(eye, -1.0)                                    # self always first
        idx = torch.sort(d, dim=-1, stable=True).indices[..., : k + 1]  # (B, N, k+1) members of e_v
        H = torch.zeros(B, N, N, device=x.device)
        H.scatter_(2, idx, 1.0)                                         # H[b, v, u] = 1: u in e_v
        if mask is not None:                                            # drop inf-distance picks
            H = H * (mask[:, None, :] | eye).float()
    return H.transpose(-1, -2).contiguous()                             # -> H[b, u, v]


def pairwise(a):
    """(B, N, N*N) incidence with one 2-member hyperedge per graph edge (i < j). Mostly for tests:
    with this H, HGNN reduces to a normalized-adjacency operator (Feng et al., Sec. 3)."""
    B, N, _ = a.shape
    iu = torch.triu_indices(N, N, offset=1, device=a.device)
    present = (a[:, iu[0], iu[1]] > 0).float()                          # (B, M)
    M = iu.shape[1]
    H = torch.zeros(B, N, M, device=a.device)
    ar = torch.arange(M, device=a.device)
    H[:, iu[0], ar] = present
    H[:, iu[1], ar] = present
    return H


def degrees(H, w=None):
    """Vertex degrees Dv = H w (B, N) and hyperedge sizes De (B, E)."""
    if w is None:
        w = torch.ones(H.shape[:1] + H.shape[2:], device=H.device)
    return (H * w[:, None, :]).sum(-1), H.sum(1)


def operator(H, w=None):
    """G = Dv^-1/2 H W De^-1 H^T Dv^-1/2, (B, N, N). Empty hyperedges and zero-degree vertices
    contribute nothing (no NaN/Inf)."""
    if w is None:
        w = torch.ones(H.shape[:1] + H.shape[2:], device=H.device)
    dv, de = degrees(H, w)
    dv_is = torch.where(dv > 0, dv.clamp_min(1e-12).rsqrt(), torch.zeros_like(dv))
    de_inv = torch.where(de > 0, 1.0 / de.clamp_min(1e-12), torch.zeros_like(de))
    Hn = H * dv_is[:, :, None]                                          # Dv^-1/2 H
    return (Hn * (w * de_inv)[:, None, :]) @ Hn.transpose(-1, -2)


def edge_mean(H, x):
    """Average member features per hyperedge: z_e = De^-1 H^T x, (B, E, F)."""
    de = H.sum(1).clamp_min(1.0)
    return (H.transpose(-1, -2) @ x) / de[..., None]


def vertex_mean_of_edges(H, z):
    """For each vertex, the mean of its hyperedges' features: Dv^-1 H z, (B, N, F)."""
    dv = H.sum(-1).clamp_min(1.0)
    return (H @ z) / dv[..., None]
