import numpy as np
from fdia import data as D


def test_load_shapes(toy_dataset):
    X, A, Y = D.load_npz(toy_dataset)
    assert X.shape == (40, 10, 4) and A.shape == (40, 10, 10) and Y.shape == (40, 10)


def test_clean_removes_nan():
    X = np.ones((2, 3, 4), np.float32); X[0, 1, 0] = np.nan
    Xc, n = D.clean(X)
    assert n == 1 and not np.isnan(Xc).any()


def test_random_split_is_partition(toy_dataset):
    _, A, _ = D.load_npz(toy_dataset)
    tr, va, te = D.make_splits(A, "random", seed=0)
    allidx = np.concatenate([tr, va, te])
    assert sorted(allidx) == list(range(len(A)))


def test_topology_split_has_no_leakage(toy_dataset):
    _, A, _ = D.load_npz(toy_dataset)
    tr, va, te = D.make_splits(A, "topology", seed=0)
    sig = lambda idx: {D.topology_signature(A[i]) for i in idx}
    assert sig(tr).isdisjoint(sig(te)) or len(te) == 0
    assert sorted(np.concatenate([tr, va, te])) == list(range(len(A)))


def test_normalized_adjacency_symmetric_with_self_loops(toy_dataset):
    _, A, _ = D.load_npz(toy_dataset)
    Ah = D.normalize_adjacency(A)
    assert np.allclose(Ah, Ah.transpose(0, 2, 1))
    assert (np.diagonal(Ah, axis1=1, axis2=2) > 0).all()


def test_stats_ignore_nan_islanded_buses():
    """Islanded buses (NaN) must not pull the scaler towards 0, globally or per bus."""
    X = np.random.default_rng(0).normal(5.0, 1.0, size=(50, 3, 4)).astype(np.float32)
    X[:10, 1, :2] = np.nan                                   # bus 1 islanded in 10 samples
    for mode in ["global", "per_bus"]:
        mean, std = D.feature_stats(X, np.arange(50), mode)
        assert np.isfinite(mean).all() and np.isfinite(std).all()
        assert np.all(np.asarray(mean)[..., :2] > 4.5)         # zero-filling would drag bus 1 towards 0
    X[:, 2, 0] = np.nan                                       # a bus that is NaN in every sample
    mean, std = D.feature_stats(X, np.arange(50), "per_bus")
    assert mean[2, 0] == 0 and std[2, 0] == 1


def test_prepare_masks_islanded_buses(tmp_path):
    from fdia.train import prepare
    rng = np.random.default_rng(0)
    X = rng.normal(1.0, 0.01, size=(30, 5, 4)).astype(np.float32)
    X[:5, 2, :2] = np.nan
    A = np.zeros((30, 5, 5), np.float32); A[:, 0, 1] = A[:, 1, 0] = 1
    f = tmp_path / "nan.npz"; np.savez(f, x=X, a=A, y=np.zeros((30, 5), np.int64))
    p = prepare(f, norm="per_bus")
    assert p["X"].shape[-1] == 5 and np.isfinite(p["X"]).all()           # +1 mask feature
    assert (p["X"][:5, 2, 4] == 1).all() and p["X"][5:, :, 4].sum() == 0
    assert np.abs(p["X"]).max() < 10                                       # no huge z-score from V = 0
    legacy = prepare(f, norm="per_bus", nan_mode="zero")
    assert legacy["X"].shape[-1] == 4


def test_prepare_adds_no_feature_without_nans(toy_dataset):
    from fdia.train import prepare
    assert prepare(toy_dataset)["X"].shape[-1] == 4


def test_per_bus_stats_leave_constant_features_unscaled():
    X = np.random.default_rng(0).normal(size=(20, 3, 4)).astype(np.float32)
    X[:, 1, 2] = 0.0                                   # e.g. a zero-injection bus
    mean, std = D.feature_stats(X, np.arange(20), "per_bus")
    assert mean.shape == (3, 4) and std[1, 2] == 1.0
    Xn = D.normalize_features(X, mean, std)
    assert np.isfinite(Xn).all() and np.allclose(Xn[:, 1, 2], 0)
