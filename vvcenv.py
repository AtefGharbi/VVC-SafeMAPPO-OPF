"""
vvcenv.py -- constrained Dec-POMDP environment for heterogeneous Volt/VAR
control (manuscript Section 3), common to the synthetic 13-bus (DistFlow)
and the IEEE 34/123-node (OpenDSS, unbalanced, per-phase) feeders.

Timing convention: at step t the agents observe the operating point solved
with load/PV of interval t and the devices' executed set points of t-1.  The
joint action a_t is applied, exogenous load/PV advance to t+1, the power flow
is solved, and reward / costs are evaluated on that post-transition state.

Execution pipeline for each device command (Section 4.4):
  (1) device projection (optional):   tap range+budget, cap budget,
      PV kappa in [0,1] + inverter circle with active-power priority,
      BESS next-state SOC interval (8a)-(8c) + inverter circle;
  (2) voltage screen (optional, PV/BESS only): first-order own-bus
      prediction  V_hat = V_t + sP (P_new - P_t) + sQ (Q_new - Q_t)
      with coefficients from the centralised simulator ('central', refreshed
      every Ts steps) or from an offline local regression table ('table',
      fully local at execution); a predicted violation is corrected by the
      minimum change of Q, then of P, and (1) is re-applied.
"""
from __future__ import annotations
import numpy as np

import profiles
from backends import make_backend
from feeders import FEEDERS

V_MIN, V_MAX = 0.95, 1.05
VTOL = 1e-4                       # numerical tolerance when counting violations
DV_REF = 0.01
DT = profiles.DT_H
T = profiles.T
TAP_STEP = 0.00625

W = dict(w_V=0.5, w_L=5.0, w_S=1.0, w_C=5.0, w_curt=5.0, w_soc=5.0, alpha=1.0)


class VVCEnv:
    def __init__(self, feeder="ieee34", projection=True, screen="central",
                 screen_Ts=8, screen_margin=0.002, weights=None, native_regs=False,
                 sens_table=None, cost_mode="mean"):
        self.spec = FEEDERS[feeder]
        self.feeder = feeder
        self.be = make_backend(self.spec)
        self.projection = projection
        self.screen = screen               # 'none' | 'central' | 'table'
        self.Ts = screen_Ts
        self.margin = screen_margin
        self.w = {**W, **(weights or {})}
        self.native_regs = native_regs
        self.sens_table = sens_table
        self.cost_mode = cost_mode      # 'mean' (eq. 7) or 'max' (worst phase-node)
        sp = self.spec
        self.n_reg = len(self.be.reg_names)
        self.n_cap = len(self.be.cap_names)
        self.ders = sp["ders"]
        self.pv_idx = [i for i, d in enumerate(self.ders) if d["type"] == "pv"]
        self.bess_idx = [i for i, d in enumerate(self.ders) if d["type"] == "bess"]
        self.n_pv, self.n_bess = len(self.pv_idx), len(self.bess_idx)
        self.d_tap = sp["d_tap_max"]
        self.tap_rng = sp["tap_range"]
        # agents (order fixed): regs, caps, PVs, BESSs
        self.agents = ([("reg", i) for i in range(self.n_reg)] + [("cap", i) for i in range(self.n_cap)]
                       + [("pv", i) for i in self.pv_idx] + [("bess", i) for i in self.bess_idx])
        self.n_agents = len(self.agents)
        # local node sets
        self.der_nodes = []
        for d in self.ders:
            nodes = self.be.bus_nodes(d["bus"])
            if d.get("phases", 3) == 1 and self.be.kind == "opendss":
                nodes = [k for k in nodes if self.be.node_names[k].endswith(f".{d['phase']}")]
            self.der_nodes.append(nodes)
        self.reg_nodes = [self.be.reg_node(i) for i in range(self.n_reg)]
        self.cap_nodes = [self.be.bus_nodes(c["bus"]) for c in sp["caps"]]
        self.p_base = self.be.p_base_load * 1.0
        self.set_native(native_regs)

    # ------------------------------------------------------------------
    def set_native(self, native):
        self.native_regs = native
        if self.be.kind == "opendss":
            self.be.set_control_mode(native)

    def _apply_exogenous(self, t):
        self.be.set_loads(self.load[t])
        self.p_avail = np.array([self.ders[i]["S"] * self.pv[t] for i in range(len(self.ders))])

    def _push_ders(self):
        for i, d in enumerate(self.ders):
            self.be.set_der(d["name"], d["bus"], self.P[i], self.Q[i])

    def reset(self, load_day, pv_day=None, init_taps=None):
        pv_day = load_day if pv_day is None else pv_day
        self.load = profiles.load_profile(load_day)
        self.pv = profiles.pv_profile(pv_day)
        self.t = 0
        nd = len(self.ders)
        self.P = np.zeros(nd); self.Q = np.zeros(nd); self.kappa = np.ones(nd)
        self.soc = np.array([0.5 if d["type"] == "bess" else 0.0 for d in self.ders])
        self.soc_min, self.soc_max = 0.1, 0.9
        self.tap_ops = np.zeros(self.n_reg, int)
        self.cap_ops = np.zeros(self.n_cap, int)
        self.cap = np.array(self.spec["cap_init"], int)
        self._apply_exogenous(0)
        for i in self.pv_idx:
            self.P[i] = self.p_avail[i]
        self._push_ders()
        self.be.set_caps(self.cap)
        # initial taps: steady state of the native regulator controls at t=0
        if init_taps is None:
            init_taps = self._native_taps()
        self.tap = np.array(init_taps, int)
        self.be.set_taps(self.tap)
        self.be.solve()
        self.V = self.be.node_voltages()
        self.prev_act = np.zeros(self.n_agents)
        self.sens = None
        if self.screen == "central":
            self._refresh_sens()
        self.stats = dict(screen=0, proj=0, decisions_cont=0, decisions_disc=0, proj_disc=0)
        return self.V

    def _native_taps(self):
        if self.be.kind != "opendss":
            # rule: put regulated bus as close as possible to 1.0 at t=0
            best, bt = 9e9, 0
            for k in range(-self.tap_rng, self.tap_rng + 1):
                self.be.set_taps([k]); self.be.solve()
                v = self.be.node_voltages()
                e = np.abs(v - 1.0).max()
                if e < best:
                    best, bt = e, k
            return [bt] * self.n_reg
        was = self.native_regs
        self.be.set_control_mode(True)
        self.be.set_taps([0] * self.n_reg)
        self.be.solve()
        taps = self.be.get_taps()
        self.be.set_control_mode(was)
        return taps

    # ------------------------------------------------------------------
    # sensitivities
    def _refresh_sens(self):
        h = self.spec["fd_step"]
        base = self.be.node_voltages()
        sP, sQ = [], []
        for i, d in enumerate(self.ders):
            nodes = self.der_nodes[i]
            self.be.set_der(d["name"], d["bus"], self.P[i] + h, self.Q[i]); self.be.solve()
            vp = self.be.node_voltages()[nodes]
            self.be.set_der(d["name"], d["bus"], self.P[i], self.Q[i] + h); self.be.solve()
            vq = self.be.node_voltages()[nodes]
            self.be.set_der(d["name"], d["bus"], self.P[i], self.Q[i])
            sP.append((vp - base[nodes]) / h); sQ.append((vq - base[nodes]) / h)
        self.be.solve()
        self.sens = (sP, sQ)

    def local_sens(self, i):
        """Sensitivity coefficients available to DER agent i at execution."""
        if self.screen == "table":
            return self.sens_table.predict(i, self.local_features(i))
        return self.sens[0][i], self.sens[1][i]

    def local_features(self, i):
        d = self.ders[i]
        v = self.V[self.der_nodes[i]]
        pl, ql = self.be.bus_load(d["bus"])
        return np.array([1.0, v.mean() - 1.0, (self.P[i] - pl), (self.Q[i] - ql)])

    # ------------------------------------------------------------------
    # device-level helpers (also used by the feasible-by-construction map)
    def bess_p_interval(self, i):
        d = self.ders[i]
        E, Pm = d["E"], d["Pmax"]
        hi = min(Pm, 0.95 * E * (self.soc[i] - self.soc_min) / DT)
        lo = -min(Pm, E * (self.soc_max - self.soc[i]) / (0.95 * DT))
        return min(lo, 0.0), max(hi, 0.0)

    def next_p_avail(self, i):
        t1 = min(self.t + 1, T)
        return self.ders[i]["S"] * self.pv[t1]

    def _project_der(self, i, p, q):
        d = self.ders[i]
        S = d["S"]
        if d["type"] == "pv":
            pa = self.next_p_avail(i)
            p = float(np.clip(p, 0.0, pa))
        else:
            lo, hi = self.bess_p_interval(i)
            p = float(np.clip(p, lo, hi))
        p = float(np.clip(p, -S, S))
        qmax = np.sqrt(max(S * S - p * p, 0.0))
        q = float(np.clip(q, -qmax, qmax))
        return p, q

    def _screen(self, i, p, q):
        sP, sQ = self.local_sens(i)
        v = self.V[self.der_nodes[i]]
        dP, dQ = p - self.P[i], q - self.Q[i]
        vh = v + sP * dP + sQ * dQ
        hi, lo = V_MAX - self.margin, V_MIN + self.margin
        if np.all((vh <= hi) & (vh >= lo)):
            return p, q, False
        d = self.ders[i]
        S = d["S"]
        over = vh.max() - hi
        under = lo - vh.min()
        sq = max(float(np.mean(sQ)), 1e-4)
        sp_ = max(float(np.mean(sP)), 1e-4)
        if over > 0 and over >= under:
            qmax = np.sqrt(max(S * S - p * p, 0.0))
            need = over / sq
            q2 = max(q - need, -qmax)
            rem = over - (q - q2) * sq
            if rem > 0:                 # still over: reduce active injection
                lo_p = 0.0 if d["type"] == "pv" else self.bess_p_interval(i)[0]
                p = max(p - rem / sp_, lo_p)
            q = q2
        elif under > 0:
            qmax = np.sqrt(max(S * S - p * p, 0.0))
            need = under / sq
            q2 = min(q + need, qmax)
            rem = under - (q2 - q) * sq
            if rem > 0 and d["type"] == "bess":
                p = min(p + rem / sp_, self.bess_p_interval(i)[1])
            q = q2
        return p, q, True

    # ------------------------------------------------------------------
    def step(self, cmd):
        """
        cmd: dict with
          'dtap' : (n_reg,) ints   (ignored when native regulators are on)
          'cap'  : (n_cap,) {0,1}
          'pq'   : (n_der, 2) physical P, Q set points (PV P = kappa*P_avail(t+1))
        """
        st = self.stats
        old_taps = self.tap.copy()
        # ---- regulators ----
        if not self.native_regs:
            dtap = np.asarray(cmd["dtap"], int)
            for r in range(self.n_reg):
                a = int(np.clip(dtap[r], -self.d_tap, self.d_tap))
                st["decisions_disc"] += 1
                if self.projection:
                    new = int(np.clip(self.tap[r] + a, -self.tap_rng, self.tap_rng))
                    room = self.spec["n_tap_max"] - self.tap_ops[r]
                    if abs(new - self.tap[r]) > room:
                        new = self.tap[r] + int(np.sign(a)) * max(room, 0)
                    if new - self.tap[r] != a:
                        st["proj_disc"] += 1
                    a = new - self.tap[r]
                else:
                    a = int(np.clip(self.tap[r] + a, -self.tap_rng, self.tap_rng)) - self.tap[r]
                self.tap[r] += a
                self.tap_ops[r] += abs(a)
            self.be.set_taps(self.tap)
        # ---- capacitors ----
        capc = np.asarray(cmd["cap"], int)
        n_cap = 0
        for c in range(self.n_cap):
            st["decisions_disc"] += 1
            want = int(capc[c] >= 1)
            if want != self.cap[c]:
                if self.projection and self.cap_ops[c] >= self.spec["n_cap_max"]:
                    st["proj_disc"] += 1
                    continue
                self.cap[c] = want
                self.cap_ops[c] += 1
                n_cap += 1
        self.be.set_caps(self.cap)
        # ---- DERs ----
        pq = np.asarray(cmd["pq"], float)
        Pn, Qn = self.P.copy(), self.Q.copy()
        for i, d in enumerate(self.ders):
            p, q = pq[i]
            st["decisions_cont"] += 1
            if self.projection:
                p2, q2 = self._project_der(i, p, q)
                if abs(p2 - p) > 1e-9 or abs(q2 - q) > 1e-9:
                    st["proj"] += 1
                p, q = p2, q2
            else:   # physical limits only: PV cannot exceed availability, SOC in [0,1]
                if d["type"] == "pv":
                    p = float(np.clip(p, 0.0, self.next_p_avail(i)))
                else:
                    E = d["E"]
                    p = float(np.clip(p, -d["Pmax"], d["Pmax"]))
                    p = min(p, 0.95 * E * self.soc[i] / DT)
                    p = max(p, -E * (1 - self.soc[i]) / (0.95 * DT))
            if self.screen != "none":
                p, q, hit = self._screen(i, p, q)
                if hit:
                    st["screen"] += 1
                    if self.projection:
                        p, q = self._project_der(i, p, q)
            Pn[i], Qn[i] = p, q
        # ---- transition ----
        self.t += 1
        self._apply_exogenous(self.t)
        self.P, self.Q = Pn, Qn
        for i in self.pv_idx:
            pa = self.p_avail[i]
            self.kappa[i] = (self.P[i] / pa) if pa > 1e-9 else 1.0
        for i in self.bess_idx:
            p = self.P[i]; E = self.ders[i]["E"]
            self.soc[i] -= DT / E * (p / 0.95 if p >= 0 else 0.95 * p)
        self._push_ders()
        conv = self.be.solve()
        if self.native_regs:
            self.tap = self.be.get_taps()
            self.tap_ops += np.abs(self.tap - old_taps)
        n_tap = int(np.abs(self.tap - old_taps).sum())
        V = self.be.node_voltages()
        self.V = V
        if self.screen == "central" and (self.t % self.Ts == 0):
            self._refresh_sens()
        return self._evaluate(V, n_cap, conv, n_tap)

    # ------------------------------------------------------------------
    def _evaluate(self, V, n_cap, conv, n_tap):
        w = self.w
        loss = self.be.losses()
        viol = np.maximum(0, V - V_MAX) + np.maximum(0, V_MIN - V)
        nviol = int(((V > V_MAX + VTOL) | (V < V_MIN - VTOL)).sum())
        pav = sum(self.p_avail[i] for i in self.pv_idx)
        curt = sum(self.p_avail[i] - self.P[i] for i in self.pv_idx)
        socv = sum(max(0, self.soc_min - self.soc[i]) + max(0, self.soc[i] - self.soc_max)
                   for i in self.bess_idx)
        invv = sum(max(0.0, np.hypot(self.P[i], self.Q[i]) - self.ders[i]["S"])
                   for i in range(len(self.ders)))
        nV = len(V)
        J = dict(
            V=float(np.mean(np.abs(V - 1.0)) / 0.05),
            L=float(loss / self.p_base),
            S=float((n_tap + w["alpha"] * n_cap) / (self.n_reg + w["alpha"] * self.n_cap)),
            C=float(viol.sum() / (nV * DV_REF)),
            curt=float(curt / self.p_base),   # curtailed energy, same unit as losses
            soc=float(socv / max(self.n_bess, 1)),
        )
        r = -(w["w_V"] * J["V"] + w["w_L"] * J["L"] + w["w_S"] * J["S"] + w["w_C"] * J["C"]
              + w["w_curt"] * J["curt"] + w["w_soc"] * J["soc"])
        cV = J["C"] if self.cost_mode == "mean" else float(viol.max() / DV_REF)
        costs = np.array([cV, J["soc"], float(invv)])
        info = dict(vvr=nviol / nV, vmin=float(V.min()), vmax=float(V.max()),
                    maxdev=float(np.abs(V - 1).max()), loss=float(loss), n_tap=n_tap,
                    n_cap=n_cap, curt=float(curt), pav=float(pav), soc_viol=float(socv),
                    inv_viol=float(invv), conv=conv, J=J,
                    sub_p=float(self.be.substation_power()))
        return r, costs, self.t >= T, info
