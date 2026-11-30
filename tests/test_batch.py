"""The GraphData / GraphBatch containers must hand models exactly what the old per-sample arrays did."""
import numpy as np
import torch
from fdia import data as D
from fdia.batch import from_arrays
from fdia.train import prepare


def test_topology_table_round_trip(toy_dataset):
    _, A, _ = D.load_npz(toy_dataset)
    table, ids = D.topology_table(A)
    assert len(table) == 2                                   # the toy set has two topologies
    assert np.array_equal(table[ids], A)


def test_topology_table_keeps_weight_differences():
    """Same lines, different admittance = different entry (hypergraph weights may depend on it)."""
    A = np.zeros((3, 2, 2), np.float32)
    A[:, 0, 1] = A[:, 1, 0] = [1.0, 1.0, 2.0]
    _, ids = D.topology_table(A)
    assert list(ids) == [0, 0, 1]


def test_batch_matches_per_sample_arrays(toy_dataset):
    X, A, Y = D.load_npz(toy_dataset)
    g = prepare(toy_dataset)
    idx = np.array([0, 25, 3, 39])
    b = g.batch(idx)
    assert torch.equal(b.a, torch.from_numpy(A[idx]))
    assert torch.equal(b.a_hat, torch.from_numpy(D.normalize_adjacency(A[idx])))
    assert torch.equal(b.x, torch.from_numpy(g.X[idx]))
    assert b.mask.all() and b.mask.dtype == torch.bool
    assert torch.equal(g.labels(idx), torch.from_numpy(Y[idx]).float())


def test_mask_marks_islanded_buses(tmp_path):
    X = np.ones((4, 3, 4), np.float32); X[1, 2, :2] = np.nan
    A = np.zeros((4, 3, 3), np.float32); A[:, 0, 1] = A[:, 1, 0] = 1
    f = tmp_path / "m.npz"; np.savez(f, x=X, a=A, y=np.zeros((4, 3), np.int64))
    b = prepare(f, frac=(0.5, 0.25, 0.25)).batch(np.arange(4))
    assert not b.mask[1, 2] and b.mask.sum() == 11


def test_from_arrays_builds_consistent_batch():
    a = torch.zeros(2, 3, 3); a[:, 0, 1] = a[:, 1, 0] = 1
    b = from_arrays(torch.randn(2, 3, 4), a)
    assert b.a_hat.shape == (2, 3, 3) and b.mask.all() and torch.allclose(b.a_hat, b.a_hat.transpose(1, 2))
