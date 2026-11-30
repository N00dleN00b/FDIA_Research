"""Hypergraph construction and the HGNN operator (docs/HYPERGRAPH_PLAN.md, section 3.2)."""
import torch
from fdia import hypergraph as HG
from fdia.batch import from_arrays
from fdia.models import build


def chain(N, B=1):
    a = torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
    return a.repeat(B, 1, 1)


def test_degrees_match_definitions():
    H = torch.tensor([[[1., 0.], [1., 1.], [0., 1.], [0., 1.]]])          # e0 = {0,1}, e1 = {1,2,3}
    w = torch.tensor([[2.0, 0.5]])
    dv, de = HG.degrees(H, w)
    assert torch.equal(de, torch.tensor([[2., 3.]]))
    assert torch.equal(dv, torch.tensor([[2., 2.5, 0.5, 0.5]]))


def test_two_uniform_hypergraph_reduces_to_graph_operator():
    """Feng et al. Sec. 3: one hyperedge per graph edge gives G = 1/2 (I + D^-1/2 A D^-1/2)."""
    torch.manual_seed(0)
    a = (torch.rand(1, 7, 7) < 0.4).float(); a = torch.triu(a, 1); a = a + a.transpose(1, 2)
    a[0, 0, 1] = a[0, 1, 0] = 1                                          # no isolated vertex needed below
    deg = a.sum(-1)
    keep = deg[0] > 0
    a = a[:, keep][:, :, keep]; deg = a.sum(-1)
    G = HG.operator(HG.pairwise(a))
    d = deg.rsqrt()
    expected = 0.5 * (torch.eye(a.shape[1]) + d[:, :, None] * a * d[:, None, :])
    assert torch.allclose(G, expected, atol=1e-6)


def test_operator_symmetric_psd_spectrum_in_unit_interval():
    torch.manual_seed(1)
    a = chain(9, B=2); x = torch.randn(2, 9, 4)
    H = torch.cat([HG.star(a, 1), HG.star(a, 2), HG.knn(x, 3)], -1)
    G = HG.operator(H)
    assert torch.allclose(G, G.transpose(1, 2), atol=1e-6)
    ev = torch.linalg.eigvalsh(G)
    assert ev.min() > -1e-5 and ev.max() < 1 + 1e-5
    assert torch.allclose(ev.max(-1).values, torch.ones(2), atol=1e-5)  # Laplacian I - G has a zero eigenvalue


def test_star_hyperedges_follow_topology():
    a = chain(6)
    s1, s2 = HG.star(a, 1), HG.star(a, 2)
    I = torch.eye(6)
    assert torch.equal(s1[0], ((I + a[0]) > 0).float())
    assert torch.equal(s2[0], (((I + a[0]) @ (I + a[0])) > 0).float())
    assert s1[0, :, 0].sum() == 2 and s2[0, :, 3].sum() == 5          # end bus: {0,1}; bus 3: {1..5}


def test_isolated_bus_has_finite_operator():
    """An islanded bus (no lines) still sits in its own hyperedge: degree >= 1, no NaN/Inf."""
    a = chain(5); a[0, 3, 4] = a[0, 4, 3] = 0; a[0, 2, 3] = a[0, 3, 2] = 0   # bus 3 isolated
    H = HG.star(a, 1)
    dv, _ = HG.degrees(H)
    assert (dv > 0).all() and torch.isfinite(HG.operator(H)).all()
    assert HG.operator(H)[0, 3, 3] == 1 and HG.operator(H)[0, 3].sum() == 1


def test_knn_members_and_tie_breaking():
    x = torch.zeros(1, 6, 2)                                            # all buses identical: pure ties
    H = HG.knn(x, 2)
    assert torch.equal(H.sum(1)[0], torch.full((6,), 3.0))               # every hyperedge has k+1 members
    assert torch.equal(torch.diagonal(H[0]), torch.ones(6))              # v is in its own hyperedge
    assert torch.equal(H[0, :, 5], torch.tensor([1., 1., 0., 0., 0., 1.]))   # ties -> lowest indices
    assert torch.equal(H, HG.knn(x, 2))                                  # deterministic


def test_knn_finds_nearest_and_skips_masked():
    x = torch.tensor([[[0.0], [0.1], [5.0], [0.2], [9.0]]])
    H = HG.knn(x, 2)
    assert set(torch.nonzero(H[0, :, 0]).flatten().tolist()) == {0, 1, 3}
    mask = torch.tensor([[True, False, True, True, True]])              # bus 1 islanded
    Hm = HG.knn(x, 2, mask)
    assert set(torch.nonzero(Hm[0, :, 0]).flatten().tolist()) == {0, 3, 2}
    assert Hm[0, 1, 1] == 1 and Hm[0, 1].sum() == 1                     # masked bus only in its own hyperedge


def test_knn_is_per_snapshot():
    """Batching must not let buses of one snapshot join hyperedges of another."""
    torch.manual_seed(2)
    x = torch.randn(3, 8, 4)
    Hb = HG.knn(x, 3)
    for b in range(3):
        assert torch.equal(Hb[b], HG.knn(x[b:b + 1], 3)[0])


def test_hgnn_receptive_field_star1():
    """One HGNN layer on 1-hop stars mixes buses up to 2 hops apart (they share a star); the deviation
    readout adds another 2. So with layers=1 the bound is 4 hops: bus 5 cannot affect bus 0."""
    N = 9
    torch.manual_seed(0)
    x = torch.randn(1, N, 4); a = chain(N)
    m = build("hgnn", 4, hidden=8, layers=1, edges=("star1",)).eval()
    with torch.no_grad():
        y = m(from_arrays(x, a))[0, 0]
        far = x.clone(); far[0, 5] += 10
        near = x.clone(); near[0, 4] += 10
        assert torch.allclose(y, m(from_arrays(far, a))[0, 0])
        assert not torch.allclose(y, m(from_arrays(near, a))[0, 0])


def test_hgnn_knn_reaches_beyond_the_topology():
    """Advisor's drawback 1: with feature-space hyperedges, a bus that is far away on the grid but has
    similar readings shares a hyperedge with bus 0 and can influence it."""
    N = 12
    torch.manual_seed(0)
    x = torch.randn(1, N, 4) * 3; a = chain(N)
    m = build("hgnn", 4, hidden=8, layers=1, edges=("star1", "knn"), k=1).eval()
    with torch.no_grad():
        y = m(from_arrays(x, a))[0, 0]
        x2 = x.clone(); x2[0, 11] = x[0, 0] + 0.01                     # far bus made a near-copy of bus 0
        assert not torch.allclose(y, m(from_arrays(x2, a))[0, 0])
        star_only = build("hgnn", 4, hidden=8, layers=1, edges=("star1",)).eval()
        assert torch.allclose(star_only(from_arrays(x, a))[0, 0], star_only(from_arrays(x2, a))[0, 0])


def test_weighted_star_scales_by_admittance():
    a = torch.zeros(1, 3, 3); a[0, 0, 1] = a[0, 1, 0] = 10.0; a[0, 1, 2] = a[0, 2, 1] = 1.0
    H = HG.weighted_star(a)
    assert torch.equal(torch.diagonal(H[0]), torch.ones(3))
    assert H[0, 0, 1] > H[0, 2, 1] > 0 and H[0, 0, 2] == 0           # stronger line = larger membership
    assert torch.isclose(H[0][a[0] > 0].mean(), torch.tensor(1.0))    # neighbour weights average 1


def test_hgnn_linear_head_and_no_residual_still_supported():
    """Ablation settings must keep working (they are compared in the HGNN experiment)."""
    g = from_arrays(torch.randn(2, 6, 4), chain(6, B=2))
    for kw in [dict(head="linear"), dict(residual=False), dict(readout="plain"), dict(edges=("wstar1", "star2", "knn"))]:
        out = build("hgnn", 4, hidden=8, **kw)(g)
        assert out.shape == (2, 6) and torch.isfinite(out).all()
