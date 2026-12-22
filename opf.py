"""
opf.py -- multi-period OPF-based Volt/VAR control (manuscript Section V-B, VI-I).

Receding-horizon, mixed-integer linear OPF over the next 16 intervals (8 h, or
the rest of the day if shorter; when truncated, each BESS must end the horizon
with at least its present SOC).  At each control step the controller

  1. sets its own network model (a separate OpenDSS circuit: the official
     feeder, or the perturbed feeder for the model-error variant) to the
     current set points and the forecast load/PV of the next interval;
  2. linearizes every monitored phase-node voltage and the network losses with
     respect to all controls (tap of each regulator, state of each capacitor,
     P and Q of each DER) by finite differences on that model;
  3. computes, for every horizon period k, the model voltages and losses at
     the forecast load/PV with the present set points (one power flow each);
  4. solves a MILP that minimizes the same weighted terms as the reward
     (voltage deviation, losses, switching, curtailment) plus a heavy penalty
     on voltage-limit slack, subject to integer taps (one step per interval),
     binary capacitors (integer in the first k_int = 4 periods, i.e. 2 h, and
     relaxed beyond, a standard receding-horizon simplification), a trust
     region on each inverter's reactive power (|dQ| <= 0.1 S per interval, so that
     the linear loss model stays valid between re-linearizations), the daily switching budgets, a 16-sided polygon for
     every inverter capability circle, and the BESS SOC dynamics;
  5. applies the first-period set points; the plant (official OpenDSS feeder)
     is then solved by the environment, so linearization and model error
     count against the OPF.

Information variants
  perfect      : exact model; exact load and PV of all horizon periods.
  matched      : exact model; forecast built only from the measurements of
                 interval t (the learned agents' timing): per-phase load
                 persistence scaled by the mean training-day load shape, and PV
                 clearness persistence times the clear-sky envelope.
  model_error  : as 'matched', with the perturbed feeder (every line length,
                 hence impedance, scaled by U(0.8, 1.2)) as the OPF's model.
  limited_obs  : (V17) no load metering.  The OPF's model has the nominal load
                 allocation (feeder 'ieee34'); the per-phase load multipliers are
                 estimated each interval from the substation per-phase active
                 power, the device set points, and the model, then forecast as in
                 'matched'.  Run on the uneven-load plant 'ieee34_hetload'.
  comm_iid     : (V17) 'matched' with an unreliable link: in each interval the
                 link is down with probability 0.2 (i.i.d., seeded per day).
  comm_outage  : (V17) 'matched' with one 4-h outage per day starting at a
                 random interval between 08:00 and 18:00 (seeded per day).
                 While the link is down the OPF receives nothing and sends
                 nothing: every device holds its last set points.
"""
from __future__ import annotations
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds

import profiles
import vvcenv
from vvcenv import V_MIN, V_MAX, DT, T
from backends import OpenDSSBackend
from feeders import FEEDERS


class _CtxBackend(OpenDSSBackend):
    """OpenDSS backend in its own DSS context (independent of the plant)."""
    def __init__(self, spec):
        import opendssdirect as odd
        self.dss = odd.NewContext()
        self.spec = spec
        self.s_base_kva = 1000.0
        self._compile()


_SHAPE = {}


def _mean_train_load():
    if "m" not in _SHAPE:
        _SHAPE["m"] = np.mean([profiles.load_profile(d) for d in profiles.TRAIN_DAYS], 0)   # (T+1,3)
        ks = []
        for d in profiles.TRAIN_DAYS:
            cs = profiles.clear_sky(d); pv = profiles.pv_profile(d)
            m = cs > 0.2
            ks.append(np.mean(pv[m] / cs[m]))
        _SHAPE["k"] = float(np.mean(ks))
    return _SHAPE["m"], _SHAPE["k"]


class MultiPeriodOPF:
    native = False

    def __init__(self, mode="perfect", margin=0.002, w_slack=200.0, horizon=16,
                 time_limit=10.0, mip_gap=5e-3, refine=True, k_int=4, tr_q=0.1):
        assert mode in ("perfect", "matched", "model_error", "limited_obs", "comm_iid", "comm_outage")
        self.mode = mode
        self.name = {"perfect": "OPF-perfect", "matched": "OPF-matched",
                     "model_error": "OPF-model error", "limited_obs": "OPF-limited measurements",
                     "comm_iid": "OPF-link loss 20%", "comm_outage": "OPF-4 h outage"}[mode]
        self._last = None; self._link = None; self._link_day = None; self._mhat = None
        self.n_link_down = 0
        self.margin, self.w_slack = margin, w_slack
        self.horizon, self.time_limit, self.mip_gap = horizon, time_limit, mip_gap
        self.refine = refine
        self.tr_q = tr_q            # trust region: |dQ| <= tr_q * S per interval (successive linearization)
        self.k_int = k_int          # periods with integer taps/capacitors (later ones relaxed)
        self.model = None
        self.solve_times = []
        self.n_fallback = 0

    # ------------------------------------------------------------------
    def _ensure_model(self, env):
        if self.model is None:
            fd = {"model_error": "ieee34_pert", "limited_obs": "ieee34"}.get(self.mode, env.feeder)
            self.model = _CtxBackend(FEEDERS[fd])
            assert self.model.node_names == env.be.node_names

    def _forecast(self, env, H):
        """Load (H,3) and PV-availability fraction (H,) for intervals t+1..t+H."""
        t = env.t
        ks = np.arange(t + 1, t + H + 1)
        if self.mode == "perfect":
            return env.load[ks], env.pv[ks]
        m, kbar = _mean_train_load()
        lt = self._estimate_load(env) if self.mode == "limited_obs" else env.load[t]
        load = lt[None, :] * m[ks] / m[t][None, :]
        cs = profiles.clear_sky(env._day)
        kc = env.pv[t] / cs[t] if cs[t] > 0.2 else kbar
        kc = float(np.clip(kc, 0.05, 1.0))
        pv = np.clip(kc * cs[ks], 0.0, 1.0)
        return load, pv

    # ------------------------------------------------------------------
    @staticmethod
    def _head_p(dssobj):
        dssobj.Circuit.SetActiveElement("Vsource.source")
        pw = np.asarray(dssobj.CktElement.Powers())
        return -pw[0:6:2]                       # per-phase kW delivered by the source

    def _estimate_load(self, env):
        """Per-phase load multipliers from the substation measurement of interval t
        (plant), given the device set points: Newton-type matching on the model."""
        pm = self._head_p(env.be.dss)            # plant (already solved for interval t)
        mdl = self.model
        mult = np.array(env.load[env.t] if self._mhat is None else self._mhat, float)
        # sensitivity of head P to each phase multiplier ~ nominal kW on that phase
        kw_ph = np.array([sum(l["kw"] / (len(l["ph"]) if hasattr(l["ph"], "__len__") else 1)
                              for l in mdl.loads if p in (l["ph"] if hasattr(l["ph"], "__len__") else [l["ph"]]))
                          for p in (1, 2, 3)])
        self._set_model(env, mult, env.tap, env.cap, env.P, env.Q)
        for _ in range(4):
            mdl.set_loads(mult); mdl.solve()
            err = pm - self._head_p(mdl.dss)
            mult = np.clip(mult + err / np.maximum(kw_ph, 1.0), 0.05, 3.0)
        self._mhat = mult
        return mult

    def _link_up(self, env):
        if self.mode not in ("comm_iid", "comm_outage"):
            return True
        if self._link_day != (env._day, getattr(env, "_pvday", None)):
            rng = np.random.default_rng(1000 * env._day + 17)
            if self.mode == "comm_iid":
                self._link = rng.random(T) >= 0.2
            else:
                st = int(rng.integers(16, 36)); self._link = np.ones(T, bool); self._link[st:st + 8] = False
            self._link_day = (env._day, getattr(env, "_pvday", None))
        return bool(self._link[env.t])

    # ------------------------------------------------------------------
    def _set_model(self, env, load, taps, cap, P, Q):
        m = self.model
        m.set_loads(load); m.set_taps(taps); m.set_caps(cap)
        for i, d in enumerate(env.ders):
            m.set_der(d["name"], d["bus"], P[i], Q[i])

    def _linearize(self, env, load1, taps, cap, P, Q):
        """Voltage (nV x nx) and loss (nx,) sensitivities at the given point."""
        m = self.model
        self._set_model(env, load1, taps, cap, P, Q)
        m.solve(); V0 = m.node_voltages(); L0 = m.losses()
        cols, gl = [], []
        nr, nc, nd = env.n_reg, env.n_cap, len(env.ders)
        for r in range(nr):
            tt = taps.copy(); s = 1 if tt[r] < env.tap_rng else -1
            tt[r] += s; m.set_taps(tt); m.solve()
            cols.append((m.node_voltages() - V0) / s); gl.append((m.losses() - L0) / s)
        m.set_taps(taps)
        for c in range(nc):
            cc = cap.copy(); cc[c] = 1 - cc[c]; s = 1 if cc[c] == 1 else -1
            m.set_caps(cc); m.solve()
            cols.append((m.node_voltages() - V0) / s); gl.append((m.losses() - L0) / s)
        m.set_caps(cap)
        h = env.spec["fd_step"]
        for i, d in enumerate(env.ders):
            for which in (0, 1):
                p, q = P[i] + h * (which == 0), Q[i] + h * (which == 1)
                m.set_der(d["name"], d["bus"], p, q); m.solve()
                cols.append((m.node_voltages() - V0) / h); gl.append((m.losses() - L0) / h)
            m.set_der(d["name"], d["bus"], P[i], Q[i])
        return np.array(cols).T, np.array(gl)

    # ------------------------------------------------------------------
    def act(self, env):
        if env.t == 0:
            self._mhat = None; self._last = None
        if not self._link_up(env) and self._last is not None:
            self.n_link_down += 1
            return dict(dtap=np.zeros(env.n_reg, int), cap=env.cap.copy(), pq=self._last.copy())
        t0 = time.time()
        self._ensure_model(env)
        H = T - env.t if self.horizon is None else min(self.horizon, T - env.t)
        load, pvf = self._forecast(env, H)
        taps0, cap0 = env.tap.copy(), env.cap.copy()
        P0, Q0 = env.P.copy(), env.Q.copy()
        A, g = self._linearize(env, load[0], taps0, cap0, P0, Q0)
        V0 = np.empty((H, env.be.n_nodes)); L0 = np.empty(H)
        m = self.model
        self._set_model(env, load[0], taps0, cap0, P0, Q0)
        for k in range(H):
            m.set_loads(load[k]); m.solve()
            V0[k] = m.node_voltages(); L0[k] = m.losses()
        cmd = self._solve_milp(env, H, A, g, V0, L0, pvf, taps0, cap0, P0, Q0)
        if self.refine and cmd is not None:
            # one successive-linearization pass around the chosen first-period point
            tp1 = taps0 + cmd["dtap"]; c1 = cmd["cap"]; Pp, Qp = cmd["_P1"], cmd["_Q1"]
            self._set_model(env, load[0], tp1, c1, Pp, Qp); m.solve()
            Vm = m.node_voltages()
            if (Vm.max() > V_MAX - self.margin + 1e-4) or (Vm.min() < V_MIN + self.margin - 1e-4):
                A2, g2 = self._linearize(env, load[0], tp1, c1, Pp, Qp)
                # base voltages shifted by the model's correction observed at the new point
                V0b = V0 + (Vm - V0[0])[None, :]
                cmd2 = self._solve_milp(env, H, A2, g2, V0b, L0, pvf, taps0, cap0, P0, Q0,
                                        lin_point=(tp1, c1, Pp, Qp))
                if cmd2 is not None:
                    cmd = cmd2
        if cmd is None:            # solver failure: hold the present set points
            self.n_fallback += 1
            cmd = dict(dtap=np.zeros(env.n_reg, int), cap=cap0.copy(),
                       pq=np.stack([np.where([d["type"] == "pv" for d in env.ders], [d["S"] for d in env.ders], P0), Q0], 1))
        self.solve_times.append(time.time() - t0)
        self._last = np.asarray(cmd["pq"], float).copy()
        return dict(dtap=cmd["dtap"], cap=cmd["cap"], pq=cmd["pq"])

    @staticmethod
    def _dx(env, taps, cap, P, Q, taps0, cap0, P0, Q0):
        d = [taps - taps0, cap - cap0]
        pq = np.stack([P - P0, Q - Q0], 1).ravel()
        return np.concatenate([np.asarray(d[0], float), np.asarray(d[1], float), pq])

    # ------------------------------------------------------------------
    def _solve_milp(self, env, H, A, g, V0, L0, pvf, taps0, cap0, P0, Q0, lin_point=None):
        """Variables per period k (block of size nb):
        tap[nr] up[nr] dn[nr] | cap[nc] sw[nc] | per DER: p, q (PV) / pd, pc, q, soc (BESS) | dev[nV] sl[nV] sm[nV]
        (sl: violation of the true limits, heavily penalized; sm: use of the safety margin, lightly penalized)"""
        nr, nc, nV = env.n_reg, env.n_cap, env.be.n_nodes
        ders = env.ders; nd = len(ders)
        w = env.w; pb = env.p_base
        # DER variable offsets inside a block
        off = 3 * nr + 2 * nc
        doff = []
        for d in ders:
            doff.append(off); off += 2 if d["type"] == "pv" else 4
        o_dev = off; o_sl = off + nV; o_sm = off + 2 * nV; nb = off + 3 * nV
        N = H * nb
        ix = lambda k, j: k * nb + j
        # linearization point (x0 of A, g)
        if lin_point is None:
            lt, lc, lP, lQ = taps0, cap0, P0, Q0
        else:
            lt, lc, lP, lQ = lin_point
        c = np.zeros(N); lb = np.zeros(N); ub = np.full(N, np.inf); integ = np.zeros(N)
        rows, cols, vals, rlo, rhi = [], [], [], [], []
        r_ = [0]

        def add(entries, lo, hi):
            for j, v in entries:
                rows.append(r_[0]); cols.append(j); vals.append(v)
            rlo.append(lo); rhi.append(hi); r_[0] += 1

        room_t = env.spec["n_tap_max"] - env.tap_ops
        room_c = env.spec["n_cap_max"] - env.cap_ops
        poly = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        cosr = np.cos(np.pi / 16)          # inner polygon: scale S by cos(pi/16)
        wS = w["w_S"] / (nr + w["alpha"] * nc)
        for k in range(H):
            # --- regulators
            for r in range(nr):
                jt, ju, jd = ix(k, r), ix(k, nr + r), ix(k, 2 * nr + r)
                lb[jt], ub[jt], integ[jt] = -env.tap_rng, env.tap_rng, int(k < self.k_int)
                ub[ju] = ub[jd] = env.d_tap
                c[ju] += wS; c[jd] += wS
                prev = [] if k == 0 else [(ix(k - 1, r), -1.0)]
                rhs = taps0[r] if k == 0 else 0.0
                add([(jt, 1.0), (ju, -1.0), (jd, 1.0)] + prev, rhs, rhs)
            # --- capacitors
            for cc in range(nc):
                jc, js = ix(k, 3 * nr + cc), ix(k, 3 * nr + nc + cc)
                lb[jc], ub[jc], integ[jc] = 0, 1, int(k < self.k_int)
                c[js] += wS * w["alpha"]
                prev = [] if k == 0 else [(ix(k - 1, 3 * nr + cc), -1.0)]
                rhs = cap0[cc] if k == 0 else 0.0
                add([(js, 1.0), (jc, -1.0)] + [(j, -v) for j, v in prev], -rhs, np.inf)   # sw >= cap_k - cap_{k-1}
                add([(js, 1.0), (jc, 1.0)] + prev, rhs, np.inf)                           # sw >= cap_{k-1} - cap_k
            # --- DERs
            for i, d in enumerate(ders):
                S = d["S"]; o = doff[i]
                if d["type"] == "pv":
                    jp, jq = ix(k, o), ix(k, o + 1)
                    pav = S * pvf[k]
                    lb[jp], ub[jp] = 0.0, pav
                    lb[jq], ub[jq] = -S, S
                    c[jp] += -w["w_curt"] / pb          # curtailment = pav - p
                    qprev = [(ix(k - 1, o + 1), -1.0)] if k else []
                    add([(jq, 1.0)] + qprev, (Q0[i] if k == 0 else 0.0) - self.tr_q * S, (Q0[i] if k == 0 else 0.0) + self.tr_q * S)
                    for ca, sa in poly:
                        add([(jp, ca), (jq, sa)], -np.inf, S * cosr)
                else:
                    jd_, jc_, jq, js = ix(k, o), ix(k, o + 1), ix(k, o + 2), ix(k, o + 3)
                    ub[jd_] = ub[jc_] = d["Pmax"]
                    lb[jq], ub[jq] = -S, S
                    lb[js], ub[js] = env.soc_min, env.soc_max
                    E = d["E"]
                    prev = [] if k == 0 else [(ix(k - 1, o + 3), -1.0)]
                    rhs = env.soc[i] if k == 0 else 0.0
                    add([(js, 1.0), (jd_, DT / (E * 0.95)), (jc_, -DT * 0.95 / E)] + prev, rhs, rhs)
                    qprev = [(ix(k - 1, o + 2), -1.0)] if k else []
                    add([(jq, 1.0)] + qprev, (Q0[i] if k == 0 else 0.0) - self.tr_q * S, (Q0[i] if k == 0 else 0.0) + self.tr_q * S)
                    for ca, sa in poly:
                        add([(jd_, ca), (jc_, -ca), (jq, sa)], -np.inf, S * cosr)
            # --- network: V = V0_k + A dx ;  dx relative to linearization point
            # control columns of A: taps(nr), caps(nc), then (P,Q) per DER
            ctl = []                      # (column in A, variable index, offset of lin point)
            for r in range(nr):
                ctl.append((r, [(ix(k, r), 1.0)], lt[r]))
            for cc in range(nc):
                ctl.append((nr + cc, [(ix(k, 3 * nr + cc), 1.0)], lc[cc]))
            for i, d in enumerate(ders):
                o = doff[i]; base = nr + nc + 2 * i
                if d["type"] == "pv":
                    ctl.append((base, [(ix(k, o), 1.0)], lP[i])); ctl.append((base + 1, [(ix(k, o + 1), 1.0)], lQ[i]))
                else:
                    ctl.append((base, [(ix(k, o), 1.0), (ix(k, o + 1), -1.0)], lP[i]))
                    ctl.append((base + 1, [(ix(k, o + 2), 1.0)], lQ[i]))
            # expression: V0[k] + sum_col A[:,col] (x_col - lin_col); V0 holds the model voltage
            # at the linearization point (the base point, or the refined point via V0b)
            cst = V0[k].copy()
            for col, _, lin in ctl:
                cst -= A[:, col] * lin
            # linear voltage expression per node: cst_n + sum_col A[n,col] * x_col
            hi_v, lo_v = V_MAX - self.margin, V_MIN + self.margin
            for n in range(nV):
                ent = []
                for col, vs, lin in ctl:
                    a = A[n, col]
                    if abs(a) > 1e-7:
                        ent += [(j, a * s) for j, s in vs]
                jdv, jsl, jsm = ix(k, o_dev + n), ix(k, o_sl + n), ix(k, o_sm + n)
                ub[jsm] = self.margin                                     # slack inside the margin band
                add(ent + [(jsl, -1.0), (jsm, -1.0)], -np.inf, hi_v - cst[n])   # V - sm - sl <= hi
                add(ent + [(jsl, 1.0), (jsm, 1.0)], lo_v - cst[n], np.inf)      # V + sm + sl >= lo
                c[jsm] += w["w_C"] / (nV * vvcenv.DV_REF)                  # margin band: light penalty
                add(ent + [(jdv, -1.0)], -np.inf, 1.0 - cst[n])           # V - 1 <= dev
                add(ent + [(jdv, 1.0)], 1.0 - cst[n], np.inf)             # 1 - V <= dev
                c[jdv] += w["w_V"] / (0.05 * nV)
                c[jsl] += self.w_slack * w["w_C"] / (nV * vvcenv.DV_REF)
            # losses (linear): w_L/pb * (L0_k + g . dx)
            for col, vs, lin in ctl:
                for j, s in vs:
                    c[j] += w["w_L"] / pb * g[col] * s
        # truncated horizon: the BESS may not end the horizon with less energy than it started with
        if H < T - env.t:
            for i, d in enumerate(ders):
                if d["type"] == "bess":
                    add([(ix(H - 1, doff[i] + 3), 1.0)], env.soc[i], np.inf)
        # daily switching budgets
        for r in range(nr):
            add([(ix(k, nr + r), 1.0) for k in range(H)] + [(ix(k, 2 * nr + r), 1.0) for k in range(H)], 0, max(room_t[r], 0))
        for cc in range(nc):
            add([(ix(k, 3 * nr + nc + cc), 1.0) for k in range(H)], 0, max(room_c[cc], 0))
        Am = sp.csr_matrix((vals, (rows, cols)), shape=(r_[0], N))
        res = milp(c, integrality=integ, bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(Am, rlo, rhi),
                   options=dict(time_limit=self.time_limit, mip_rel_gap=self.mip_gap, disp=False))
        if res.x is None:
            return None
        x = res.x
        tap1 = np.array([int(round(x[ix(0, r)])) for r in range(nr)])
        cap1 = np.array([int(round(x[ix(0, 3 * nr + cc)])) for cc in range(nc)])
        pq = np.zeros((nd, 2)); P1 = np.zeros(nd); Q1 = np.zeros(nd)
        for i, d in enumerate(ders):
            o = doff[i]
            if d["type"] == "pv":
                p, q = x[ix(0, o)], x[ix(0, o + 1)]
                pav = d["S"] * pvf[0]
                # curtailment is sent as a power limit; no curtailment -> no limit
                pq[i] = [d["S"] if p >= pav - 1e-4 else p, q]
            else:
                p, q = x[ix(0, o)] - x[ix(0, o + 1)], x[ix(0, o + 2)]
                pq[i] = [p, q]
            P1[i], Q1[i] = (min(pq[i, 0], d["S"] * pvf[0]) if d["type"] == "pv" else pq[i, 0]), pq[i, 1]
        return dict(dtap=tap1 - taps0, cap=cap1, pq=pq, _P1=P1, _Q1=Q1)
