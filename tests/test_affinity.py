"""Advisor's learned-affinity model (slides 5-6): the formula, its gradient path, and its known pitfall."""
import pytest
import torch
from fdia import affinity as AF
from fdia.batch import from_arrays
from fdia.models import build


def chain(N, B=1):
    a = torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
    return a.repeat(B, 1, 1)


def full_mask(B, N):
    return torch.ones(B, N, dtype=torch.bool)


def test_affinity_is_a_distribution_over_candidates():
    torch.manual_seed(0)
    h = torch.randn(2, 6, 8); a = chain(6, B=2)
    for nb in ["physical", "khop3", "all"]:
        cand = AF.candidate_mask(a, full_mask(2, 6), nb)
        S = AF.Affinity(8)(h, cand)
        assert torch.allclose(S.sum(-1), torch.ones(2, 6), atol=1e-6)
        assert (S[~cand] == 0).all() and (torch.diagonal(S, dim1=1, dim2=2) == 0).all()


def test_physical_neighbourhood_is_one_hop():
    cand = AF.candidate_mask(chain(5), full_mask(1, 5), "physical")
    assert cand[0, 2].tolist() == [False, True, False, True, False]


def test_masked_buses_are_never_candidates():
    mask = torch.tensor([[True, True, False, True]])
    cand = AF.candidate_mask(chain(4), mask, "all")
    assert not cand[0, :, 2].any() and not cand[0, 2].any()


def test_slide5_form_gives_every_bus_the_same_ranking_when_N_is_all_buses():
    """The pitfall: a^T[W1 h_i || W2 h_j] = u_i + v_j, so with N(i) = all buses every bus's top-k is the
    global top-k of v_j, skipping only itself: at most k+1 distinct member sets in the whole grid.
    GATv2 fixes it. Point for the advisor (slide 5, N(i)). Shown with LeakyReLU; with ReLU the
    ranking is the same but ties at 0 make the top-k arbitrary among the tied buses."""
    torch.manual_seed(0)
    N, k = 12, 3
    h = torch.randn(1, N, 8)
    cand = AF.candidate_mask(chain(N), full_mask(1, N), "all")
    torch.manual_seed(1)
    aff = AF.Affinity(8, form="gat", act="leaky")
    S = aff(h, cand)
    v = aff.a2(aff.W2(h))[0, :, 0]                              # the j-only term
    for i in range(N):
        order = [j for j in torch.argsort(v, descending=True).tolist() if j != i]
        assert set(torch.topk(S[0, i], k).indices.tolist()) == set(order[:k])
    tops = {frozenset(torch.topk(S[0, i], k).indices.tolist()) for i in range(N)}
    assert len(tops) <= k + 1
    torch.manual_seed(1)
    S2 = AF.Affinity(8, form="gatv2", act="leaky")(h, cand)
    tops2 = {frozenset(torch.topk(S2[0, i], k).indices.tolist()) for i in range(N)}
    assert len(tops2) > k + 1                                   # GATv2: rankings differ between buses


def test_hard_membership_gives_affinity_no_gradient_soft_does():
    """Picking top-k members passes no gradient: with hard 0/1 membership a, W1, W2 never learn."""
    torch.manual_seed(0)
    g = from_arrays(torch.randn(2, 8, 4), chain(8, B=2))
    for soft, learns in [(False, False), (True, True)]:
        m = build("affinity", 4, hidden=8, soft=soft, act="leaky", neighborhood="all")
        m(g).sum().backward()
        aff = [p for n, p in m.named_parameters() if ".aff." in n]
        got = all(p.grad is not None and p.grad.abs().sum() > 0 for p in aff)
        assert got == learns, f"soft={soft}"


def test_hyperedges_contain_self_and_top_k():
    S = torch.tensor([[[0.0, 0.7, 0.2, 0.1], [0.5, 0.0, 0.5, 0.0], [0.1, 0.1, 0.0, 0.8], [0.3, 0.3, 0.4, 0.0]]])
    H = AF.affinity_hyperedges(S, k=2, soft=True)
    assert H[0, 0, 0] == 1 and H[0, 1, 0] == pytest.approx(0.7) and H[0, 2, 0] == pytest.approx(0.2) and H[0, 3, 0] == 0
    Hh = AF.affinity_hyperedges(S, k=2, soft=False)
    assert Hh[0, :, 0].tolist() == [1.0, 1.0, 1.0, 0.0]


def test_topk_never_picks_outside_the_candidate_set():
    S = torch.tensor([[[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]]])   # bus 0 has one candidate
    H = AF.affinity_hyperedges(S, k=2)
    assert H[0, 2, 0] == 0


@pytest.mark.parametrize("kw", [dict(), dict(form="gatv2", act="leaky", neighborhood="all"),
                                dict(neighborhood="khop3"), dict(use_star=False), dict(soft=False)])
def test_affinity_model_settings_run(kw):
    g = from_arrays(torch.randn(2, 7, 4), chain(7, B=2))
    out = build("affinity", 4, hidden=8, **kw)(g)
    assert out.shape == (2, 7) and torch.isfinite(out).all()
