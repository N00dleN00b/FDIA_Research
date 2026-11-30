"""Physics-based reference detector: AC weighted-least-squares state estimation + bad-data detection.

This is what a control centre runs, and what an FDIA is supposed to evade. Given the true network
model (including the transformers the learned models never see), it estimates the state from the
measurements z = [theta, V, P, Q] of every bus and flags measurements that disagree with physics:

  * snapshot level: chi-square test on J = sum(r^2) / sigma^2           (classic bad-data detection)
  * bus level:      largest normalized residual r_N = r / (sigma sqrt(1 - leverage)) at P and Q

Its accuracy on a dataset is a practical ceiling for "can this attack be seen in these
measurements at all?". If it is near chance, so will every learned model be.

Conventions match data_generation.py (professor's generator): P, Q are pandapower res_bus values
/ sn_mva, i.e. load convention (positive = consumption, shunt consumption included), so
P + jQ = -V conj(Y V) with Y built WITHOUT bus shunts.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class NetworkModel:
    n: int
    base_mva: float
    bus: np.ndarray            # ppc bus table with shunts zeroed
    branch: np.ndarray         # ppc branch table, rows 0..n_lines-1 = net.line order, then trafos
    n_lines: int
    line_from: np.ndarray
    line_to: np.ndarray
    line_y_ohm: np.ndarray     # 1/|z| in 1/ohm, exactly as data_generation.py computes it


def load_model(case="case118"):
    import warnings
    import pandapower as pp
    import pandapower.networks as pn
    from pandapower.pypower.idx_bus import BS, GS
    net = getattr(pn, case)()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp.runpp(net)
    assert list(net._pd2ppc_lookups["bus"][: len(net.bus)]) == list(range(len(net.bus)))
    bus = net._ppc["bus"].copy(); bus[:, GS] = 0; bus[:, BS] = 0
    r = net.line.r_ohm_per_km * net.line.length_km; x = net.line.x_ohm_per_km * net.line.length_km
    z = np.sqrt(r ** 2 + x ** 2).values
    return NetworkModel(n=len(net.bus), base_mva=float(net._ppc["baseMVA"]), bus=bus,
                        branch=net._ppc["branch"].copy(), n_lines=len(net.line),
                        line_from=net.line.from_bus.values.astype(int), line_to=net.line.to_bus.values.astype(int),
                        line_y_ohm=np.where(z > 0, 1.0 / np.where(z > 0, z, 1), 1000.0).astype(np.float32))


def line_status_from_adjacency(model, A):
    """Which lines were in service, recovered from one adjacency matrix.

    The generator writes adj[f, t] = y for each in-service line in index order, so parallel lines
    overwrite each other. Returns (status (n_lines,) bool, n_ambiguous): a lower-index parallel line
    whose status is hidden by a later one is assumed in service and counted as ambiguous.
    Transformers are never switched by the generator, so they are always in service.
    """
    status = np.zeros(model.n_lines, bool); ambiguous = 0
    pairs = {}
    for k in range(model.n_lines):
        pairs.setdefault(tuple(sorted((model.line_from[k], model.line_to[k]))), []).append(k)
    for (f, t), ks in pairs.items():
        val = A[f, t]
        if val == 0:
            continue
        # the last in-service line (highest index) is the one whose y was written
        match = [k for k in ks if np.isclose(model.line_y_ohm[k], val, rtol=1e-5)]
        if not match:
            raise ValueError(f"adjacency value {val} on ({f},{t}) matches no line")
        last = match[-1]
        status[last] = True
        lower = [k for k in ks if k < last]
        status[lower] = True
        ambiguous += len(lower)
    return status, ambiguous


def ybus(model, line_status):
    from pandapower.pypower.idx_brch import BR_STATUS
    from pandapower.pypower.makeYbus import makeYbus
    br = model.branch.copy()
    br[: model.n_lines, BR_STATUS] = line_status.astype(float)
    Y, _, _ = makeYbus(model.base_mva, model.bus, br)
    return np.asarray(Y.todense())


def _jacobian(Y, V):
    """dS/dtheta, dS/d|V| for S = V conj(Y V) (PYPOWER formulas, dense)."""
    I = Y @ V
    dV, dI, Vn = np.diag(V), np.diag(I), np.diag(V / np.abs(V))
    dS_dth = 1j * dV @ np.conj(dI - Y @ dV)
    dS_dvm = dV @ np.conj(Y @ Vn) + np.conj(dI) @ Vn
    return dS_dth, dS_dvm


def wls_bdd(Y, x, sigma, iters=8, tol=1e-9):
    """AC state estimation on one snapshot.

    Y     : (K, K) admittance matrix of the buses kept (no shunts)
    x     : (K, 4) measured [V, theta, P, Q] (load convention)
    sigma : measurement noise std (same for all measurements, as in the generator)
    Returns dict with J (chi-square statistic), dof, normalized residuals rN (K, 4) per [V, theta, P, Q].
    """
    K = len(x)
    z = np.concatenate([x[:, 1], x[:, 0], x[:, 2], x[:, 3]])        # [theta, V, P, Q]
    th, vm = x[:, 1].astype(float).copy(), x[:, 0].astype(float).copy()
    I_K, Z_K = np.eye(K), np.zeros((K, K))
    for _ in range(iters):
        V = vm * np.exp(1j * th)
        S = V * np.conj(Y @ V)
        h = np.concatenate([th, vm, -S.real, -S.imag])
        dth, dvm = _jacobian(Y, V)
        H = np.block([[I_K, Z_K], [Z_K, I_K], [-dth.real, -dvm.real], [-dth.imag, -dvm.imag]])
        dx, *_ = np.linalg.lstsq(H, z - h, rcond=None)
        th += dx[:K]; vm += dx[K:]
        if np.abs(dx).max() < tol:
            break
    V = vm * np.exp(1j * th); S = V * np.conj(Y @ V)
    r = z - np.concatenate([th, vm, -S.real, -S.imag])
    dth, dvm = _jacobian(Y, V)
    H = np.block([[I_K, Z_K], [Z_K, I_K], [-dth.real, -dvm.real], [-dth.imag, -dvm.imag]])
    Q, _ = np.linalg.qr(H)
    lev = (Q ** 2).sum(1)                                            # diag of the hat matrix
    rN = r / (sigma * np.sqrt(np.clip(1 - lev, 1e-12, None)))
    rN = rN.reshape(4, K).T[:, [1, 0, 2, 3]]                         # back to [V, theta, P, Q] per bus
    return {"J": float((r ** 2).sum() / sigma ** 2), "dof": 2 * K, "rN": rN}


def score_dataset(X, A, model, sigma, progress=None):
    """Run WLS + BDD on every snapshot.

    Returns bus_score (S, N) = rN_P^2 + rN_Q^2 (NaN for islanded buses, which the estimator
    cannot see), J (S,), dof (S,), and the number of ambiguous parallel-line statuses.
    """
    S_, N = X.shape[:2]
    score = np.full((S_, N), np.nan); J = np.zeros(S_); dof = np.zeros(S_, int)
    cache, n_amb = {}, 0
    for s in range(S_):
        key = (A[s] > 0).tobytes() + A[s].tobytes()
        if key not in cache:
            st, amb = line_status_from_adjacency(model, A[s])
            cache[key] = (ybus(model, st), amb)
        Y, amb = cache[key]; n_amb += amb
        keep = ~np.isnan(X[s]).any(-1)
        k = np.flatnonzero(keep)
        out = wls_bdd(Y[np.ix_(k, k)], X[s, k].astype(float), sigma)
        score[s, k] = out["rN"][:, 2] ** 2 + out["rN"][:, 3] ** 2
        J[s], dof[s] = out["J"], out["dof"]
        if progress and (s + 1) % 500 == 0:
            progress(s + 1, S_)
    return {"bus_score": score, "J": J, "dof": dof, "ambiguous_lines": n_amb, "topologies": len(cache)}
