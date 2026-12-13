"""Causal mask M in {0,1}^{G x C} (G = 3 action groups, C = 12 resilience channels + cost).

(a) Structural ground truth, derived from the model structure (no simulation):
    the state dependency graph is read from the sparsity of the analytic Jacobian (union over random states
    with all inputs active), the action -> state incidence from f(input on) - f(input off). Two graphs:
      * full graph: every edge; its transitive closure is the "total" reachability;
      * first-order graph = the chain of SPEC C3, action -> protection / compromise of the group's own assets ->
        stresses Phi (incl. the physical grid states they depend on) -> s_ij, plus the own-subsystem link
        s_F,j / s_D,j -> s_Rc,j. Excluded edge classes: compromise contagion c_b -> c_a (a != b, IT/OT graph A),
        inter-subsystem cascades s_i,j' -> s_i,j (W), and the recovery feedback s_Rc,j -> s_F,j / s_D,j.
    The cost channel is reachable from every group (every non-no-op action has a cost).
(b) Learned from randomised interventions (E3): window outcome Y_c(e,k) = sum_{j=k}^{k+W-1} r_c(e,j) regressed
    on the action indicators of group g at epoch k (3 action types), adjusted for the other groups' indicators
    and pre-treatment / exogenous covariates (deficits 1 - s_ij(t_k) of all 12 channels, red pressure per group
    in the window; the development red is open-loop, so red actions are exogenous). Test statistic: the
    regression sum of squares of g's three indicators after Frisch-Waugh-Lovell residualisation. p-values from
    a randomisation test (g's assignments permuted across all (episode, epoch) units; valid under the sharp null
    of no effect of g on channel c because assignments are i.i.d.). Multiple testing: Benjamini-Hochberg at
    q = 0.05 over all G x C hypotheses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import CHANNELS, GROUPS

N_RES = 12


# ------------------------------------------------------------------------------------------- structural
def _node_types(m):
    t = np.empty(m.n, dtype=object)
    t[m.od:m.oc] = "phys"
    t[m.oc:m.oal] = "c"
    t[m.oal:m.os] = "alpha"
    for i in range(12):
        t[m.os + i] = "sFD" if i < 8 else "sRc"
    return t


def dependency_graph(env, n_states=6, seed=0):
    """Boolean adjacency E[i, j] = True if dx_i/dt depends on x_j (union over random states)."""
    m = env.model
    rng = np.random.default_rng(seed)
    E = np.zeros((m.n, m.n), bool)
    for _ in range(n_states):
        m.set_epoch_inputs(0.0, rng.uniform(0.2, 1, m.na), rng.uniform(0.2, 1, m.na), 0.7, 0.8,
                           np.ones(3, bool), np.zeros(3, bool), np.ones(3, bool), np.zeros(3, bool))
        X = np.r_[env.x_eq, np.zeros(m.NQ)]
        X[:m.oc] += 0.02 * rng.standard_normal(m.oc)
        X[m.oc:m.os] = rng.uniform(0.1, 0.9, 2 * m.na)
        X[m.os:m.n] = rng.uniform(0.3, 0.95, 12)
        J = m.jac_aug(30.0 + rng.uniform(0, 60), X).toarray()[:m.n, :m.n]
        E |= J != 0
    np.fill_diagonal(E, False)
    m.reset_inputs()
    return E


def input_incidence(env, n_states=6, seed=1):
    """D[g][type] = boolean vector of states whose RHS changes when the action is applied."""
    m = env.model
    rng = np.random.default_rng(seed)
    D = {g: {a: np.zeros(m.n, bool) for a in ("harden", "isolate", "restore")} for g in range(3)}
    for _ in range(n_states):
        th = rng.uniform(0.2, 1, m.na)
        X = np.r_[env.x_eq, np.zeros(m.NQ)]
        X[:m.oc] += 0.02 * rng.standard_normal(m.oc)
        X[m.oc:m.os] = rng.uniform(0.1, 0.9, 2 * m.na)
        X[m.os:m.n] = rng.uniform(0.3, 0.95, 12)
        t = 100.0                                  # after the 60 s ramp: isolation effects complete
        z = np.zeros(3, bool)
        m.set_epoch_inputs(0.0, th, th, 0.8, 0.8, z, z, z, z)
        f0 = m.f_aug(t, X)[:m.n]
        for g in range(3):
            for a in ("harden", "isolate", "restore"):
                v = [z.copy(), z.copy(), z.copy()]
                v[("harden", "isolate", "restore").index(a)][g] = True
                m.set_epoch_inputs(0.0, th, th, 0.8, 0.8, v[0], v[1], v[2], z)
                f1 = m.f_aug(t, X)[:m.n]
                D[g][a] |= np.abs(f1 - f0) > 1e-14 * (1 + np.abs(f0))
    m.reset_inputs()
    return D


def first_order_filter(env, E):
    """Remove the excluded edge classes (contagion, cascades, Rc feedback) from E."""
    m = env.model
    typ = _node_types(m)
    F = E.copy()
    c_idx = np.arange(m.oc, m.oal)
    F[np.ix_(c_idx, c_idx)] = False                              # contagion c_b -> c_a
    s0 = m.os
    for i in range(2):                                           # F, D rows
        for j in range(4):
            for jp in range(4):
                if jp != j:
                    F[s0 + 4 * i + j, s0 + 4 * i + jp] = False   # cascade within criterion
            F[s0 + 4 * i + j, s0 + 8 + j] = False                # Rc feedback -> F/D
    F[np.ix_(c_idx, np.arange(s0, m.n))] = False                 # resilience -> cyber feedback (restore)
    return F, typ


def reach(E, src):
    """Nodes reachable from boolean source vector src along E[i, j] (j -> i)."""
    seen = src.copy()
    frontier = src.copy()
    while frontier.any():
        new = E[:, frontier].any(axis=1) & ~seen
        seen |= new
        frontier = new
    return seen


def structural_masks(env):
    m = env.model
    E = dependency_graph(env)
    D = input_incidence(env)
    F, typ = first_order_filter(env, E)
    M1 = np.zeros((3, len(CHANNELS)), int)
    Mfull = np.zeros((3, len(CHANNELS)), int)
    direct = {}
    own_c = {g: np.zeros(m.n, bool) for g in range(3)}
    for g in range(3):
        own_c[g][m.oc + env.gidx[g]] = True
    is_c = np.zeros(m.n, bool)
    is_c[m.oc:m.oal] = True
    for g in range(3):
        src = D[g]["harden"] | D[g]["isolate"] | D[g]["restore"]
        src1 = src & (~is_c | own_c[g])            # first order: only g's own compromise states
        r1 = reach(F, src1)
        rf = reach(E, src)
        M1[g, :12] = r1[m.os:m.n]
        Mfull[g, :12] = rf[m.os:m.n]
        M1[g, 12] = Mfull[g, 12] = 1
        direct[GROUPS[g]] = {a: {"n_states": int(D[g][a].sum()),
                                 "n_states_first_order": int((D[g][a] & (~is_c | own_c[g])).sum()),
                                 "kinds": sorted(set(typ[D[g][a]]))} for a in D[g]}
    edges = {"n_edges_full": int(E.sum()), "n_edges_first_order": int(F.sum())}
    return M1, Mfull, direct, edges


# ------------------------------------------------------------------------------------------- learned
def window_outcomes(R, W):
    """R: (n_ep, K, C) -> Y: (n_ep, K-W+1, C) window sums."""
    cs = np.cumsum(np.concatenate([np.zeros((R.shape[0], 1, R.shape[2])), R], axis=1), axis=1)
    return cs[:, W:] - cs[:, :-W]


def build_design(A, R, S0, RED, W):
    """A (n,K,3) actions, R (n,K,C) rewards, S0 (n,K,12) s at t_k, RED (n,K,3) red levels.
    Returns Y (N,C), T (3, N, 3) indicators per group, Z (N, p) covariates."""
    n, K, _ = A.shape
    Kw = K - W + 1
    Y = window_outcomes(R, W).reshape(n * Kw, -1)
    Ak = A[:, :Kw]
    T = np.stack([np.stack([(Ak[..., g] == a).reshape(-1) for a in (1, 2, 3)], axis=1).astype(float)
                  for g in range(3)])
    redw = window_outcomes(RED.astype(float), W).reshape(n * Kw, 3)
    deficit = (1.0 - S0[:, :Kw]).reshape(n * Kw, 12)
    return Y, T, deficit, redw


def _resid(Q, M):
    return M - Q @ (Q.T @ M)


def perm_test(Y, T, Zbase, n_perm=1999, seed=0):
    """p-values (3 groups x C channels) of the randomisation test described in the module docstring."""
    rng = np.random.default_rng(seed)
    N, C = Y.shape
    P = np.ones((3, C))
    stat = np.zeros((3, C))
    for g in range(3):
        others = np.concatenate([T[h] for h in range(3) if h != g], axis=1)
        Z = np.column_stack([np.ones(N), others, Zbase])
        Q, _ = np.linalg.qr(Z)
        Yr = _resid(Q, Y)

        def ssr(Tg):
            Tr = _resid(Q, Tg)
            G = Tr.T @ Tr + 1e-12 * np.eye(3)
            B = np.linalg.solve(G, Tr.T @ Yr)              # (3, C)
            return np.einsum("ic,ic->c", Tr.T @ Yr, B)      # projection SS per channel
        s0 = ssr(T[g])
        stat[g] = s0
        cnt = np.ones(C)
        for _ in range(n_perm):
            pi = rng.permutation(N)
            cnt += ssr(T[g][pi]) >= s0 - 1e-15 * np.abs(s0)
        P[g] = cnt / (n_perm + 1)
    return P, stat


def effect_estimates(Y, T, Zbase):
    """FWL least-squares effects of each action type (vs no-op) of each group: B (3 groups, 3 types, C)."""
    N, C = Y.shape
    B = np.zeros((3, 3, C))
    for g in range(3):
        others = np.concatenate([T[h] for h in range(3) if h != g], axis=1)
        Q, _ = np.linalg.qr(np.column_stack([np.ones(N), others, Zbase]))
        Yr, Tr = _resid(Q, Y), _resid(Q, T[g])
        B[g] = np.linalg.solve(Tr.T @ Tr + 1e-12 * np.eye(3), Tr.T @ Yr)
    return B


def relevance(B, ncols=12):
    """Per group, max over action types of |effect|, normalised by the group's largest channel effect."""
    rel = np.abs(B).max(axis=1)[:, :ncols]
    return rel / np.maximum(rel.max(axis=1, keepdims=True), 1e-300)


def bh(P, q=0.05):
    p = P.ravel()
    m = len(p)
    order = np.argsort(p)
    thr = q * np.arange(1, m + 1) / m
    ok = p[order] <= thr
    rej = np.zeros(m, bool)
    if ok.any():
        kmax = np.nonzero(ok)[0].max()
        rej[order[:kmax + 1]] = True
    return rej.reshape(P.shape)


def shd(Mhat, Mtrue, cols=slice(0, 12)):
    a, b = Mhat[:, cols], Mtrue[:, cols]
    tp = int(((a == 1) & (b == 1)).sum())
    fp = int(((a == 1) & (b == 0)).sum())
    fn = int(((a == 0) & (b == 1)).sum())
    return {"shd": fp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan}


# ---------------------------------------------------------------------------- masks used by E4 (frozen choices)
TAU_REL = 0.05          # relevance threshold (development-time choice after the first E3 pass; ROUNDS R5.3)
N_LEARN = 200           # interventional episodes per seed for the learned mask (subset 0 of the E3 rollouts)
W_LEARN = 10


def e4_masks(res_dir, seed):
    """Masks (3 x 13) for P-cm-M1, P-cm-learned and P-cm-oracle of development seed `seed` from E3 outputs."""
    import json
    res_dir = Path(res_dir)
    per = json.loads((res_dir / f"e3_seed{seed}.json").read_text(encoding="utf-8"))
    M1 = np.array(per["M1"], int)
    # oracle: significance mask AND relevance >= TAU_REL (cost column kept as tested)
    Mor = np.array(per["M_oracle"], int)
    Mor[:, :12] &= (np.array(per["oracle_rel_magnitude"]) >= TAU_REL).astype(int)
    # learned: BH mask of the first N_LEARN episodes (W = 10) AND estimated relevance >= TAU_REL
    row = [r for r in per["discovery"] if r["W"] == W_LEARN and r["n"] == N_LEARN and r["subset"] == 0][0]
    Mh = np.array([int(c) for c in row["mask"]]).reshape(3, 13)
    z = np.load(res_dir / f"e3_rollouts_seed{seed}.npz")
    A, R, S0, RED = z["A"][:N_LEARN], z["R"][:N_LEARN].astype(float), z["S0"][:N_LEARN].astype(float), z["RED"][:N_LEARN]
    Y, T, deficit, redw = build_design(A, R, S0, RED, W_LEARN)
    B = effect_estimates(Y, T, np.column_stack([deficit, redw]))
    Mh[:, :12] &= (relevance(B) >= TAU_REL).astype(int)
    return {"P-cm-M1": M1, "P-cm-learned": Mh, "P-cm-oracle": Mor, "P-tucker": M1}
