"""DHGNN building blocks: dynamic hyperedge construction, vertex and hyperedge convolution."""
import torch
from fdia import dhgnn as DH
from fdia.batch import from_arrays
from fdia.models import build


def chain(N, B=1):
    a = torch.diag(torch.ones(N - 1), 1) + torch.diag(torch.ones(N - 1), -1)
    return a.repeat(B, 1, 1)


def test_knn_edges_self_first_and_nearest():
    h = torch.tensor([[[0.0], [0.1], [5.0], [0.2], [9.0]]])
    idx, val = DH.knn_edges(h, 2)
    assert idx.shape == (1, 5, 1, 3) and val.all()
    assert idx[0, 0, 0].tolist() == [0, 1, 3] and (idx[0, :, 0, 0] == torch.arange(5)).all()


def test_knn_edges_skip_masked_buses():
    h = torch.tensor([[[0.0], [0.1], [5.0], [0.2]]])
    mask = torch.tensor([[True, False, True, True]])
    idx, val = DH.knn_edges(h, 2, mask)
    assert 1 not in idx[0, 0, 0][val[0, 0, 0]].tolist()
    assert idx[0, 1, 0, 0] == 1 and val[0, 1, 0].tolist() == [True, False, False]   # masked bus: only itself


def test_kmeans_separates_blobs_and_is_deterministic():
    torch.manual_seed(0)
    h = torch.cat([torch.randn(1, 6, 2) * 0.05, torch.randn(1, 6, 2) * 0.05 + 10, torch.randn(1, 6, 2) * 0.05 - 10], 1)
    assign, cent = DH.kmeans(h, 3)
    groups = [set(assign[0, i:i + 6].tolist()) for i in (0, 6, 12)]
    assert all(len(g) == 1 for g in groups) and len(set().union(*groups)) == 3
    assert torch.equal(assign, DH.kmeans(h, 3)[0])


def test_kmeans_masked_and_more_clusters_than_points():
    h = torch.tensor([[[0.0], [1.0], [2.0]]])
    assign, cent = DH.kmeans(h, 5, mask=torch.tensor([[True, True, False]]))
    assert assign[0, 2] == -1 and cent.shape[1] == 3 and torch.isfinite(cent).all()


def test_kmeans_edges_members_share_a_cluster_and_start_with_v():
    torch.manual_seed(1)
    h = torch.cat([torch.randn(1, 5, 2) * 0.1, torch.randn(1, 5, 2) * 0.1 + 8], 1)
    idx, val = DH.kmeans_edges(h, C=2, S=1, K=4)
    assign, _ = DH.kmeans(h, 2)
    for v in range(10):
        members = idx[0, v, 0][val[0, v, 0]]
        assert members[0] == v and (assign[0, members] == assign[0, v]).all()


def test_star_edges_follow_topology_and_truncate_by_distance():
    a = torch.zeros(1, 5, 5)
    for u in (1, 2, 3, 4):
        a[0, 0, u] = a[0, u, 0] = 1                                    # bus 0 = hub
    h = torch.tensor([[[0.0], [3.0], [1.0], [2.0], [9.0]]])
    idx, val = DH.star_edges(a, h, K=3)
    assert idx[0, 0, 0].tolist() == [0, 2, 3]                          # hub + its 2 nearest neighbours
    assert idx[0, 4, 0][val[0, 4, 0]].tolist() == [4, 0]               # leaf: itself + hub only


def test_vertex_conv_ignores_masked_members():
    torch.manual_seed(0)
    vc = DH.VertexConv(4, 6, K=3)
    Xe = torch.randn(2, 3, 4); val = torch.tensor([[True, True, False], [True, False, False]])
    z = vc(Xe, val)
    Xe2 = Xe.clone(); Xe2[0, 2] += 100; Xe2[1, 1:] -= 50
    assert torch.allclose(z, vc(Xe2, val))


def test_edge_conv_attention_is_a_distribution_over_valid_hyperedges():
    ec = DH.EdgeConv(4, 8)
    z = torch.randn(2, 3, 5, 4); emask = torch.ones(2, 3, 5, dtype=torch.bool); emask[0, 0, 3:] = False
    _, beta = ec(z, emask)
    assert torch.allclose(beta.sum(-1), torch.ones(2, 3)) and beta[0, 0, 3:].abs().max() < 1e-6


def test_dhgnn_is_batch_independent():
    """Hyperedges (kNN, k-means) are built per snapshot: a sample's output must not depend on the batch."""
    torch.manual_seed(0)
    x = torch.randn(4, 8, 4); a = chain(8, B=4)
    m = build("dhgnn", 4, hidden=8, clusters=3, K=4).eval()
    with torch.no_grad():
        full = m(from_arrays(x, a))
        for b in range(4):
            assert torch.allclose(full[b], m(from_arrays(x[b:b + 1], a[b:b + 1]))[0], atol=1e-5)


def test_dhgnn_dynamic_hyperedges_change_between_layers():
    """With dynamic=True the layer-2 hypergraph comes from learned embeddings, not the raw input."""
    torch.manual_seed(0)
    x = torch.randn(1, 10, 4); a = chain(10)
    m = build("dhgnn", 4, hidden=8, edges=("knn",), k=3).eval()
    h = torch.relu(m.inp(x))
    assert not torch.equal(m.hyperedges(x, a, torch.ones(1, 10, dtype=torch.bool))[0],
                           m.hyperedges(h, a, torch.ones(1, 10, dtype=torch.bool))[0])


def test_dhgnn_ablation_settings_run():
    g = from_arrays(torch.randn(2, 7, 4), chain(7, B=2))
    for kw in [dict(dynamic=False), dict(edge_att=False), dict(vertex="mean"), dict(edges=("star",)),
               dict(edges=("knn", "kmeans"))]:
        out = build("dhgnn", 4, hidden=8, clusters=3, K=4, **kw)(g)
        assert out.shape == (2, 7) and torch.isfinite(out).all()
