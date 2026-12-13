"""Controlled D1 twin: the D1 ``Model`` subclassed with per-epoch control inputs (no D1 file edited).

Inputs held by the model and changed only at decision-epoch boundaries t_k (the integrator is restarted there):
  red      : per-asset intrusion pressure, smooth C2 ramp from the previous to the new level,
             theta_a(t) = theta_prev,a + (theta_new,a - theta_prev,a) * smootherstep((t - t_k)/ramp)   (as D1's pulse)
             campaign threat tau(t) (D1's tau_c * pulse) ramped the same way.
  blue     : harden   -> baseline protection p0_a += dp (cap p_max) for the assets of the group;
             isolate  -> asset-graph edges of the group cut (rows/cols of A zeroed), external ingress
                         theta_a scaled by (1 - zeta_iso), the cyber-physical control function removed
                         (LAA load manipulation lambda_a -> 0, FDIA bias beta_fdi -> 0, PLC water term removed)
                         and a functionality stress k_iso added to Phi_F,j of the dependent subsystem j;
                         lambda_a and beta_fdi move with the same smootherstep ramp as the red input (a step
                         change of the load / governor bias excites the electromechanical modes and needs
                         ~10^3 integrator steps per epoch);
             restore  -> c_a' -= k_rest * s_Rc,j(a) * c_a for the assets of the group.
The D1 right-hand side is used unchanged: D1's ``pulse`` is replaced by 1 and ``theta_bar`` / ``scen.tau_c``
are set to the ramped inputs before every call of D1's ``f``/``jac`` (both are affine in these inputs, so this is
exact). Extra terms (restore, isolation stress) are added to f and to the analytic Jacobian.

Augmented state X = [x | q], q = 13 quadratures over the current epoch (reset to 0 at t_k):
  q_ij' = 1 - s_ij (12)       -> reward channels r_ij,k = -q_ij(t_k + Delta) / T_ep
  q_w'  = omega_COI^2  (1)    -> RMS COI frequency deviation over the epoch (telemetry)
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .d1bridge import d1model

Model = d1model.Model
Scenario = d1model.Scenario
smootherstep = d1model.smootherstep
iG, iT, iC, iW = 0, 1, 2, 3


class TwinModel(Model):
    NQ = 13

    def __init__(self, grid, assets, groups, p0, adaptive, dp, ramp=60.0, cp=None, rp=None, pp=None):
        na = assets.na
        sc = Scenario(name="D3", t0=0.0, dur=1e15, ramp=ramp, tau_c=0.0, theta_bar=np.zeros(na),
                      p0=p0, adaptive=adaptive)
        super().__init__(grid, assets, sc, pp=pp, cp=cp, rp=rp, physical=True)
        self.groups = groups                        # dict name -> asset index array
        self.gnames = list(groups)
        self.dp = dp
        self.ramp = float(ramp)
        self.A_base = self.A.copy()
        self.p0_base = self.p0.copy()
        self.laa_lam_base = self.laa_lam.copy()
        self.fdi_beta_base = self.fdi_beta.copy()
        self.plc_base = self.plc.copy()
        self.asset_sub = np.asarray(assets.subsys)
        self.n_aug = self.n + self.NQ
        self.Mtot = float(self.M.sum())
        self.mw = self.M / self.Mtot
        self._prepare_fast()
        self.use_fast = True
        self.reset_inputs()

    def _prepare_fast(self):
        """Constant arrays for f_fast (same mathematics as D1 Model.f, fewer temporaries)."""
        nb, ne = self.nb, self.ne
        Binc = np.zeros((nb, ne))
        Binc[self.ei, np.arange(ne)] += 1.0
        Binc[self.ej, np.arange(ne)] -= 1.0
        self._Binc = Binc
        self._BincT = np.ascontiguousarray(Binc.T)
        self._gen_bus = np.asarray(self.grid.gen_bus)
        self._inv_ng = 1.0 / self.ng_
        self._inv_ne = 1.0 / ne
        self._inv_nl = 1.0 / self.nl
        self._inv_cap2 = 1.0 / self.cap ** 2
        self._wt2 = self.rp.omega_tol ** 2
        self._WT = np.ascontiguousarray(self.W.T)
        self._thdot = np.zeros(nb)
        self._th = np.zeros(nb)

    # ------------------------------------------------------------------ inputs
    def reset_inputs(self):
        na = self.na
        self.t_k = 0.0
        self.th_prev = np.zeros(na)
        self.th_new = np.zeros(na)
        self.tau_prev = 0.0
        self.tau_new = 0.0
        self.ingress = np.ones(na)
        self.rest_rate = np.zeros(na)
        self.iso_stress = np.zeros(4)
        self.p0 = self.p0_base.copy()
        self.A = self.A_base.copy()
        self.A_dense = self.A.toarray()
        self.laa_lam = self.laa_lam_base.copy()
        self.fdi_beta = self.fdi_beta_base.copy()
        self.lam_prev = self.lam_new = self.laa_lam_base.copy()
        self.fdi_prev = self.fdi_new = self.fdi_beta_base.copy()
        self.plc = self.plc_base.copy()
        self.theta_bar = np.zeros(na)
        self.scen.tau_c = 0.0
        # rule-based comparators of B1 (coordinator request, Phase 2); None = D1's adaptive rule unchanged
        self.alpha_drive = None      # per-asset target of alpha held over the epoch (B1-alarm: group alarm 0/1)
        self.alpha_mask = None       # per-asset 0/1 factor on D1's sigmoid target (B1-managed: managed groups only)

    def _phys_multipliers(self, isolate):
        lam = self.laa_lam_base.copy()
        fdi = self.fdi_beta_base.copy()
        for gi, gname in enumerate(self.gnames):
            if isolate[gi]:
                idx = self.groups[gname]
                lam[np.isin(self.laa_a, idx)] = 0.0
                fdi[np.isin(self.fdi_a, idx)] = 0.0
        return lam, fdi

    def set_epoch_inputs(self, t_k, th_prev, th_new, tau_prev, tau_new, harden, isolate, restore,
                         isolate_prev=None):
        """harden/isolate/restore/isolate_prev: boolean per group (order self.gnames)."""
        dp, na = self.dp, self.na
        self.t_k = float(t_k)
        self.th_prev, self.th_new = np.asarray(th_prev, float), np.asarray(th_new, float)
        self.tau_prev, self.tau_new = float(tau_prev), float(tau_new)
        p0 = self.p0_base.copy()
        ingress = np.ones(na)
        rest = np.zeros(na)
        iso_stress = np.zeros(4)
        keep = np.ones(na, bool)
        plc_keep = np.ones(len(self.plc_base), bool)
        for gi, gname in enumerate(self.gnames):
            idx = self.groups[gname]
            if harden[gi]:
                p0[idx] = np.minimum(p0[idx] + dp.dp_harden, self.pmax)
            if restore[gi]:
                rest[idx] = dp.k_rest
            if isolate[gi]:
                ingress[idx] = 1.0 - dp.zeta_iso
                keep[idx] = False
                plc_keep &= ~np.isin(self.plc_base, idx)
                for j in np.unique(self.asset_sub[idx]):
                    iso_stress[j] += dp.k_iso
        self.p0 = p0
        self.ingress = ingress
        self.rest_rate = rest
        self.iso_stress = iso_stress
        if keep.all():
            self.A = self.A_base
        else:
            D = sp.diags(keep.astype(float))
            self.A = (D @ self.A_base @ D).tocsr()
            self.A.eliminate_zeros()
        self.A_dense = self.A.toarray()
        if isolate_prev is None:
            isolate_prev = np.zeros(len(self.gnames), bool)
        self.lam_prev, self.fdi_prev = self._phys_multipliers(isolate_prev)
        self.lam_new, self.fdi_new = self._phys_multipliers(isolate)
        self.plc = self.plc_base[plc_keep]

    def pulse(self, t):          # inputs are set explicitly (see module docstring)
        return 1.0

    def _inputs_at(self, t):
        r = smootherstep((t - self.t_k) / self.ramp) if self.ramp > 0 else 1.0
        self.theta_bar = (self.th_prev + (self.th_new - self.th_prev) * r) * self.ingress
        self.scen.tau_c = self.tau_prev + (self.tau_new - self.tau_prev) * r
        self.laa_lam = self.lam_prev + (self.lam_new - self.lam_prev) * r
        self.fdi_beta = self.fdi_prev + (self.fdi_new - self.fdi_prev) * r

    # ------------------------------------------------------------------ fast RHS (verified against D1 f in E1)
    def f_fast(self, t, x, out):
        """D1 Model.f (pulse = 1, inputs already set) written into out[:n]."""
        self.nfev += 1
        rp = self.rp
        d = x[self.od:self.ow]
        w = x[self.ow:self.oxi]
        xi = x[self.oxi:self.oc]
        c = x[self.oc:self.oal]
        al = x[self.oal:self.os]
        s = x[self.os:self.n]
        th = self._th
        th[self.nonref] = d
        dth = self._BincT @ th
        F = self.K * np.sin(dth)
        Pflow = self._Binc @ F
        Pd = self.Pd0_L.copy()
        Pd[self.laa_l] *= 1.0 + self.laa_lam * c[self.laa_a]
        thdot_L = (-Pd - Pflow[self.load_bus]) / self.Dl
        thdot = self._thdot
        thdot[self._gen_bus] = w
        thdot[self.load_bus] = thdot_L
        out[self.od:self.ow] = thdot[self.nonref] - w[self.r_g]
        out[self.ow:self.oxi] = (self.Pnet_g + xi - self.Dg * w - Pflow[self._gen_bus]) / self.M
        wb = w.copy()
        wb[self.fdi_g] += self.fdi_beta * c[self.fdi_a]
        out[self.oxi:self.oc] = (-xi - wb / self.Rg) / self.Tg
        p = self.p0 + (self.pmax - self.p0) * al
        u = self.theta_bar + self.A_dense @ c
        out[self.oc:self.oal] = self.beta * (1 - c) * u * (1 - p) - self.gam * p * c
        if self.eta > 0:
            if self.alpha_drive is not None:
                out[self.oal:self.os] = self.eta * (self.alpha_drive - al)
            else:
                z = (c - self.cp.c_th) / self.cp.eps
                tgt = 0.5 * (1.0 + np.tanh(0.5 * z))
                if self.alpha_mask is not None:
                    tgt = tgt * self.alpha_mask
                out[self.oal:self.os] = self.eta * (tgt - al)
        else:
            out[self.oal:self.os] = 0.0
        # stresses (D1 _stress)
        Selc = self.Sel @ c
        lc = self.laa_lam * c[self.laa_a]
        laa_term = rp.kL * (lc @ lc) / len(lc)
        plc_term = rp.kW * c[self.plc].sum() / len(self.plc) if len(self.plc) else 0.0
        dF = (F - self.F0)
        tp = thdot_L[self.pump_l]
        PhiF = np.array([rp.kF * (w @ w) * self._inv_ng / self._wt2,
                         rp.kT * (dF * dF) @ self._inv_cap2 * self._inv_ne,
                         rp.kF * (thdot_L @ thdot_L) * self._inv_nl / self._wt2 + laa_term,
                         plc_term + rp.kF * (tp @ tp) / len(tp) / self._wt2])
        Pj = self.Sel @ p
        Th = rp.kV * self.Vc * self.scen.tau_c
        SFD = s[:8].reshape(2, 4)
        sR = s[8:]
        R = Th[:, None] * (1 - Pj[None, :]) + self.kappa[:, None] * ((1 - SFD) @ self._WT)
        R[0] += PhiF
        R[1] += rp.kD * Selc
        out[self.os:self.os + 8] = (-R * SFD + self.rho * sR[None, :] * (1 - SFD)).ravel()
        out[self.os + 8:self.n] = -self.mu * (2 - s[0:4] - s[4:8]) * sR + rp.rho_Rc * (1 - sR)

    # ------------------------------------------------------------------ augmented RHS / Jacobian
    def f_aug(self, t, X):
        n = self.n
        x = X[:n]
        self._inputs_at(t)
        out = np.empty(self.n_aug)
        if self.use_fast:
            self.f_fast(t, x, out)
        else:
            out[:n] = Model.f(self, t, x)
        c = x[self.oc:self.oal]
        s = x[self.os:]
        sR = s[8:]
        if self.rest_rate.any():
            out[self.oc:self.oal] -= self.rest_rate * sR[self.asset_sub] * c
        if self.iso_stress.any():
            out[self.os:self.os + 4] -= self.iso_stress * s[:4]
        out[n:n + 12] = 1.0 - s
        w = x[self.ow:self.oxi]
        wc = float(self.mw @ w)
        out[n + 12] = wc * wc
        return out

    def jac_aug(self, t, X):
        n = self.n
        x = X[:n]
        self._inputs_at(t)
        J = Model.jac(self, t, x)
        rows, cols, vals = [], [], []
        c = x[self.oc:self.oal]
        s = x[self.os:]
        sR = s[8:]
        if self.rest_rate.any():
            a = np.nonzero(self.rest_rate)[0]
            jsub = self.asset_sub[a]
            rows += [self.oc + a, self.oc + a]
            cols += [self.oc + a, self.os + 8 + jsub]
            vals += [-self.rest_rate[a] * sR[jsub], -self.rest_rate[a] * c[a]]
        if self.iso_stress.any():
            j = np.nonzero(self.iso_stress)[0]
            rows.append(self.os + j); cols.append(self.os + j); vals.append(-self.iso_stress[j])
        if self.eta > 0 and (self.alpha_drive is not None or self.alpha_mask is not None):
            # cancel (part of) D1's d alpha'/d c = eta * sg (1 - sg) / eps
            z = (c - self.cp.c_th) / self.cp.eps
            sg = 0.5 * (1.0 + np.tanh(0.5 * z))
            keep = 0.0 if self.alpha_drive is not None else self.alpha_mask
            aa = np.arange(self.na)
            rows.append(self.oal + aa); cols.append(self.oc + aa)
            vals.append(-(1.0 - keep) * self.eta * sg * (1 - sg) / self.cp.eps)
        # quadrature rows
        rows.append(n + np.arange(12)); cols.append(self.os + np.arange(12)); vals.append(-np.ones(12))
        w = x[self.ow:self.oxi]
        wc = float(self.mw @ w)
        rows.append(np.full(self.ng_, n + 12)); cols.append(self.ow + np.arange(self.ng_))
        vals.append(2.0 * wc * self.mw)
        Jc = J.tocoo()
        R = np.concatenate([Jc.row] + [np.asarray(r) for r in rows])
        C = np.concatenate([Jc.col] + [np.asarray(c_) for c_ in cols])
        V = np.concatenate([Jc.data] + [np.asarray(v) for v in vals])
        Ja = sp.csr_matrix((V, (R, C)), shape=(self.n_aug, self.n_aug))
        Ja.sum_duplicates()
        return Ja

    def jac_aug_fd(self, t, X, rel=1e-6):
        n = self.n_aug
        Jd = np.zeros((n, n))
        for k in range(n):
            hk = rel * max(1.0, abs(X[k]))
            Xp = X.copy(); Xp[k] += hk
            Xm = X.copy(); Xm[k] -= hk
            Jd[:, k] = (self.f_aug(t, Xp) - self.f_aug(t, Xm)) / (2 * hk)
        return Jd
