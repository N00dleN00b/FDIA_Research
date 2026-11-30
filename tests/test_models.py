import numpy as np
import pytest
import torch
from fdia.batch import from_arrays
from fdia.models import MODELS, build


def chain_batch(B=3, N=10, F=4, seed=0):
    torch.manual_seed(seed)
    a = torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
    return from_arrays(torch.randn(B, N, F), a.repeat(B, 1, 1))


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_shape_and_backward(name):
    g = chain_batch()
    m = build(name, g.x.shape[-1], n_nodes=g.x.shape[1], hidden=16)
    out = m(g)
    assert out.shape == (3, 10) and torch.isfinite(out).all()
    out.sum().backward()
    for n, p in m.named_parameters():                   # no dead branch: every weight must be able to learn
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, f"{name}.{n} gets zero gradient"


@pytest.mark.parametrize("name", [n for n in MODELS if n not in ("cnn", "prior")])
def test_permutation_equivariance(name):
    """Renumbering buses must renumber the outputs and change nothing else. (The CNN reads buses as a
    sequence, and the prior is a per-bus-index table, so both are excluded by design.)"""
    g = chain_batch(B=2, N=8)
    m = build(name, 4, n_nodes=8, hidden=16).eval()
    perm = torch.randperm(8, generator=torch.Generator().manual_seed(1))
    gp = from_arrays(g.x[:, perm], g.a[:, perm][:, :, perm])
    with torch.no_grad():
        assert torch.allclose(m(g)[:, perm], m(gp), atol=1e-5)


@pytest.mark.parametrize("name,hops", [("gcn", 3), ("ggnn", 3)])
def test_receptive_field_is_bounded_by_hops(name, hops):
    """Advisor's 'drawback 2' made testable: a bus beyond the model's hop range cannot affect bus 0.
    GCN: 3 layers -> 3 hops. GGNN: 3 propagation steps -> 3 hops."""
    N = 10
    g = chain_batch(B=1, N=N)
    m = build(name, 4, hidden=16).eval()
    x2 = g.x.clone(); x2[0, hops + 1] += 10.0                    # just outside the range
    x3 = g.x.clone(); x3[0, hops] += 10.0                        # just inside
    with torch.no_grad():
        y = m(g)[0, 0]
        assert torch.allclose(y, m(from_arrays(x2, g.a))[0, 0])
        assert not torch.allclose(y, m(from_arrays(x3, g.a))[0, 0])


def test_gat_ignores_non_neighbours():
    """Changing a bus that is not connected to bus 0 must not change GAT's output at bus 0."""
    from fdia.models import GATLayer
    torch.manual_seed(0)
    N = 5
    a = torch.eye(N)[None]; a[0, 0, 1] = a[0, 1, 0] = 1
    layer = GATLayer(4, 8)
    x = torch.randn(1, N, 4)
    y1 = layer(x, a)[0, 0]
    x2 = x.clone(); x2[0, 4] += 10
    assert torch.allclose(y1, layer(x2, a)[0, 0])


def test_prior_needs_n_nodes():
    with pytest.raises(ValueError):
        build("prior", 4)


def test_prior_learns_attack_frequency(toy_dataset):
    """On the toy set only bus 2 is ever attacked: the prior must rank it first. It still cannot reach
    ROC-AUC 1: bus 2 is unattacked in half the snapshots and the prior scores those identically."""
    from fdia.train import fit, prepare
    model, test, _ = fit("prior", prepare(toy_dataset), epochs=60, patience=60, lr=0.1, verbose=False)
    assert model.bias.argmax().item() == 2 and 0.9 < test["roc_auc"] < 1.0
