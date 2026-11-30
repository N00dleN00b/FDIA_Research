"""The physics reference detector (AC WLS state estimation + bad-data detection) is only a
useful ceiling if it is exact on clean data and sensitive to attacks. These tests check both
against pandapower's own AC power flow, using the generator's measurement conventions."""
import warnings

import numpy as np
import pytest

pp = pytest.importorskip("pandapower")
pytestmark = pytest.mark.pandapower
import pandapower.networks as pn  # noqa: E402
from fdia import physics as P  # noqa: E402


def snapshot(case, trip=()):
    """Clean features exactly as data_generation.py builds them, plus its adjacency."""
    net = getattr(pn, case)()
    for k in trip:
        net.line.at[k, "in_service"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp.runpp(net)
    x = np.column_stack([net.res_bus.vm_pu, np.radians(net.res_bus.va_degree),
                         net.res_bus.p_mw.fillna(0) / net.sn_mva, net.res_bus.q_mvar.fillna(0) / net.sn_mva])
    A = np.zeros((len(net.bus),) * 2, np.float32)
    for _, ln in net.line[net.line.in_service].iterrows():
        r, xx = ln.r_ohm_per_km * ln.length_km, ln.x_ohm_per_km * ln.length_km
        z = np.sqrt(r ** 2 + xx ** 2) if r ** 2 + xx ** 2 > 0 else 0.001
        A[int(ln.from_bus), int(ln.to_bus)] = A[int(ln.to_bus), int(ln.from_bus)] = 1.0 / z
    return x, A


@pytest.fixture(scope="module")
def m14():
    return P.load_model("case14")


@pytest.fixture(scope="module")
def m118():
    return P.load_model("case118")


def test_line_status_recovered_from_adjacency(m14):
    _, A = snapshot("case14", trip=(3,))
    st, amb = P.line_status_from_adjacency(m14, A)
    assert not st[3] and st.sum() == m14.n_lines - 1 and amb == 0


def test_parallel_lines_are_flagged_ambiguous(m118):
    """case118 has 7 parallel pairs that the generator's adjacency merges."""
    _, A = snapshot("case118")
    st, amb = P.line_status_from_adjacency(m118, A)
    assert st.all() and amb == 7


@pytest.mark.parametrize("trip", [(), (3,)])
def test_clean_snapshot_has_zero_residual(m14, trip):
    """Noise-free measurements are explained exactly by the estimated state."""
    x, A = snapshot("case14", trip)
    st, _ = P.line_status_from_adjacency(m14, A)
    out = P.wls_bdd(P.ybus(m14, st), x, sigma=0.005)
    assert out["J"] < 1e-6


def test_noisy_snapshot_J_follows_chi_square(m14):
    """With Gaussian noise of the stated sigma, J averages its degrees of freedom."""
    x, A = snapshot("case14")
    Y = P.ybus(m14, P.line_status_from_adjacency(m14, A)[0])
    rng = np.random.default_rng(0)
    Js = [P.wls_bdd(Y, x + rng.normal(0, 0.005, x.shape), 0.005)["J"] for _ in range(200)]
    dof = 2 * len(x)
    assert abs(np.mean(Js) - dof) < 0.15 * dof


def test_attack_is_localized_by_normalized_residual(m14):
    """A P/Q change on one bus (generator-style, no a = Hc) gives that bus the largest residual."""
    x, A = snapshot("case14")
    Y = P.ybus(m14, P.line_status_from_adjacency(m14, A)[0])
    def attack(m):
        xa = x.copy(); xa[9, 2] += m; xa[9, 3] += m / 2
        return P.wls_bdd(Y, xa, 0.005)
    out = attack(0.05)
    score = out["rN"][:, 2] ** 2 + out["rN"][:, 3] ** 2
    assert score.argmax() == 9
    assert np.isclose(attack(0.10)["J"] / out["J"], 4.0, rtol=0.05)   # linear regime: J ~ magnitude^2


def test_angle_measurements_hide_injection_attacks(m14):
    """Documents a property of the professor's measurement set, not a bug: because every bus also
    reports theta with the same noise as P, the estimator absorbs a P change into a small angle
    shift. A 0.05 pu attack (2.5x the generator's maximum, 10 sigma on P) raises J by less than
    the noise alone contributes on average (dof = 28), so snapshot-level BDD cannot see it."""
    x, A = snapshot("case14")
    Y = P.ybus(m14, P.line_status_from_adjacency(m14, A)[0])
    xa = x.copy(); xa[9, 2] += 0.05; xa[9, 3] += 0.025
    out = P.wls_bdd(Y, xa, 0.005)
    assert out["J"] < out["dof"]


def test_score_dataset_handles_islanded_buses(m14):
    x, A = snapshot("case14")
    X = np.stack([x, x]); X[1, 13, :2] = np.nan                  # bus 13 "islanded" in sample 1
    out = P.score_dataset(X, np.stack([A, A]), m14, 0.005)
    assert np.isnan(out["bus_score"][1, 13]) and np.isfinite(out["bus_score"][0]).all()
    assert out["topologies"] == 1
