"""
baselines.py -- non-learning controllers evaluated on exactly the same
environment, scenarios, device ratings and limits as the learned policies.

* NoControl     : taps fixed at their t=0 values, capacitors at initial state,
                  PV at unity power factor without curtailment, BESS idle.
* Conventional  : industry-style local Volt/VAR control:
                  - regulators: OpenDSS native RegControl with the feeder's
                    official settings (vreg, band, LDC R/X) on the OpenDSS
                    feeders; on the synthetic feeder a rule-based tap
                    controller (band 1.0 +/- 0.0125 p.u. at the regulated bus);
                  - capacitors: local voltage control (ON below 0.985 p.u.,
                    OFF above 1.035 p.u., min of own-bus phases / max);
                  - PV and BESS inverters: IEEE 1547-2018 Category B default
                    Volt-VAR curve (0.92/0.98/1.02/1.08 p.u.; +/-44% of rating)
                    and Volt-Watt curve for PV (1.06 -> 1.10 p.u.);
                  - BESS active power: fixed time-of-use schedule (charge
                    10:00-15:00, discharge 17:00-21:00 at rated power).
                  Volt-VAR/Volt-Watt is iterated to its quasi-static
                  steady state within each 30-min interval.
* OracleOPF     : centralised, perfect-information, per-interval optimisation
                  of the same reward with a heavy voltage penalty, solved by
                  coordinate search over taps, capacitor states and DER Q
                  (and PV curtailment), evaluating every candidate with the
                  full power flow.  BESS P follows the Conventional schedule
                  (myopic optimisation cannot plan SOC).  It is a reference
                  with information no deployable controller has, not an
                  upper bound on the multi-period optimum.
"""
from __future__ import annotations
import numpy as np
import vvcenv
from vvcenv import V_MIN, V_MAX


def _pv_full(env):
    return [[env.next_p_avail(i), 0.0] if d["type"] == "pv" else [0.0, 0.0]
            for i, d in enumerate(env.ders)]


class NoControl:
    name = "No control"
    native = False

    def act(self, env):
        return dict(dtap=np.zeros(env.n_reg, int), cap=env.cap.copy(), pq=np.array(_pv_full(env)))


def vv_curve(v):
    """IEEE 1547-2018 Cat. B default Volt-VAR, Q as fraction of rating (+ = inject)."""
    return float(np.interp(v, [0.92, 0.98, 1.02, 1.08], [0.44, 0.0, 0.0, -0.44]))


def vw_curve(v):
    return float(np.interp(v, [1.06, 1.10], [1.0, 0.0]))


def bess_schedule(env, i):
    hour = (env.t + 1) * vvcenv.DT
    d = env.ders[i]
    if 10 <= hour < 15:
        return -d["Pmax"]
    if 17 <= hour < 21:
        return d["Pmax"]
    return 0.0


class Conventional:
    name = "Conventional VVC"
    native = True       # uses OpenDSS RegControl where available

    def __init__(self, iters=6):
        self.iters = iters

    def act(self, env):
        n = len(env.ders)
        # capacitors: local voltage control
        cap = env.cap.copy()
        for c in range(env.n_cap):
            v = env.V[env.cap_nodes[c]]
            if v.min() < 0.985:
                cap[c] = 1
            elif v.max() > 1.035:
                cap[c] = 0
        # regulators (synthetic feeder only; OpenDSS uses native RegControl)
        dtap = np.zeros(env.n_reg, int)
        if not env.native_regs:
            for r in range(env.n_reg):
                v = env.V[env.reg_nodes[r]].mean()
                if v < 1.0 - 0.0125:
                    dtap[r] = min(env.d_tap, int(np.ceil((1.0 - v) / vvcenv.TAP_STEP)))
                elif v > 1.0 + 0.0125:
                    dtap[r] = -min(env.d_tap, int(np.ceil((v - 1.0) / vvcenv.TAP_STEP)))
        pq = np.zeros((n, 2))
        for i, d in enumerate(env.ders):
            v = env.V[env.der_nodes[i]].mean()
            S = d["S"]
            if d["type"] == "pv":
                p = env.next_p_avail(i) * vw_curve(env.V[env.der_nodes[i]].max())
            else:
                p = bess_schedule(env, i)
            pq[i] = [p, vv_curve(v) * S]
        return dict(dtap=dtap, cap=cap, pq=pq, vv=True)


def run_conventional_step(env, ctrl):
    """Conventional step with quasi-static Volt-VAR iteration: the inverter
    curves are evaluated on the voltages of a trial solve and re-applied
    (damped) until the set points settle, then the real step is taken."""
    cmd = ctrl.act(env)
    if ctrl.iters <= 0:
        return env.step(cmd)
    be = env.be
    # trial solves at t+1 conditions, without committing state
    t1 = env.t + 1
    be.set_loads(env.load[t1])
    pq = cmd["pq"].copy()
    be.set_caps(cmd["cap"])
    if not env.native_regs:
        be.set_taps(np.clip(env.tap + cmd["dtap"], -env.tap_rng, env.tap_rng))
    for _ in range(ctrl.iters):
        for i, d in enumerate(env.ders):
            p, q = env._project_der(i, *pq[i])
            be.set_der(d["name"], d["bus"], p, q)
        be.solve()
        V = be.node_voltages()
        for i, d in enumerate(env.ders):
            v = V[env.der_nodes[i]]
            qn = vv_curve(v.mean()) * d["S"]
            pq[i, 1] = 0.5 * pq[i, 1] + 0.5 * qn
            if d["type"] == "pv":
                pn = env.next_p_avail(i) * vw_curve(v.max())
                pq[i, 0] = 0.5 * pq[i, 0] + 0.5 * pn
    # restore present-interval state, then take the real step
    be.set_loads(env.load[env.t]); be.set_caps(env.cap); be.set_taps(env.tap)
    env._push_ders()
    cmd["pq"] = pq
    return env.step(cmd)


class OracleOPF:
    name = "Centralised OPF (oracle)"
    native = False

    def __init__(self, sweeps=2, w_viol=200.0):
        self.sweeps = sweeps
        self.w_viol = w_viol

    def _score(self, env, taps, cap, pq):
        be = env.be
        be.set_taps(taps); be.set_caps(cap)
        for i, d in enumerate(env.ders):
            be.set_der(d["name"], d["bus"], pq[i, 0], pq[i, 1])
        be.solve()
        V = be.node_voltages()
        viol = (np.maximum(0, V - (V_MAX - 0.001)) + np.maximum(0, (V_MIN + 0.001) - V)).sum()
        w = env.w
        loss = be.losses() / env.p_base
        dev = np.mean(np.abs(V - 1)) / 0.05
        sw = (np.abs(taps - env.tap).sum() + np.abs(cap - env.cap).sum()) / (env.n_reg + env.n_cap)
        curt = sum(env.next_p_avail(i) - pq[i, 0] for i in env.pv_idx) / env.p_base
        return (self.w_viol * viol / (len(V) * 0.01) + w["w_V"] * dev + w["w_L"] * loss
                + w["w_S"] * sw + w["w_curt"] * curt)

    def act(self, env):
        be = env.be
        t1 = env.t + 1
        be.set_loads(env.load[t1])
        taps = env.tap.copy(); cap = env.cap.copy()
        pq = np.array(_pv_full(env), float)
        for i in env.bess_idx:
            pq[i, 0] = env._project_der(i, bess_schedule(env, i), 0.0)[0]
        best = self._score(env, taps, cap, pq)
        room = env.spec["n_tap_max"] - env.tap_ops
        for _ in range(self.sweeps):
            improved = False
            for r in range(env.n_reg):
                for dlt in range(-env.d_tap, env.d_tap + 1):
                    nt = env.tap[r] + dlt
                    if dlt == taps[r] - env.tap[r] or abs(nt) > env.tap_rng or abs(dlt) > room[r]:
                        continue
                    cand = taps.copy(); cand[r] = nt
                    s = self._score(env, cand, cap, pq)
                    if s < best - 1e-9:
                        best, taps, improved = s, cand, True
            for c in range(env.n_cap):
                if env.cap_ops[c] >= env.spec["n_cap_max"] and cap[c] == env.cap[c]:
                    continue
                cand = cap.copy(); cand[c] = 1 - cand[c]
                s = self._score(env, taps, cand, pq)
                if s < best - 1e-9:
                    best, cap, improved = s, cand, True
            for i, d in enumerate(env.ders):
                S = d["S"]
                ps = [pq[i, 0]]
                if d["type"] == "pv":
                    pa = env.next_p_avail(i)
                    ps = sorted(set([pa, 0.85 * pa, 0.7 * pa, 0.5 * pa, pq[i, 0]]), reverse=True)
                for p in ps:
                    qm = np.sqrt(max(S * S - p * p, 0))
                    for f in (-1, -0.5, -0.25, 0, 0.25, 0.5, 1):
                        cand = pq.copy(); cand[i] = [p, f * qm]
                        s = self._score(env, taps, cap, cand)
                        if s < best - 1e-9:
                            best, pq, improved = s, cand, True
            if not improved:
                break
        be.set_loads(env.load[env.t]); be.set_caps(env.cap); be.set_taps(env.tap)
        env._push_ders()
        return dict(dtap=taps - env.tap, cap=cap, pq=pq)


class ConventionalDelayed(Conventional):
    """Conventional VVC restricted to the learned agents' information: every
    set point (RegControl taps, capacitor states, Volt-VAR/Volt-Watt P and Q)
    is settled on the measurements of interval t and then held, open loop,
    during interval t+1."""
    name = "Conventional VVC (matched information)"
    native = False


def run_conventional_delayed_step(env, ctrl):
    be = env.be
    cmd = Conventional.act(ctrl, env)        # capacitor rule and initial curves on V_t
    pq = cmd["pq"].copy()
    taps = env.tap.copy()
    if be.kind == "opendss":                 # RegControl settles on interval-t load
        be.set_control_mode(True)
        be.set_taps(env.tap); be.set_caps(cmd["cap"])
    for _ in range(ctrl.iters):
        for i, d in enumerate(env.ders):
            p, q = env._project_der(i, *pq[i])
            be.set_der(d["name"], d["bus"], p, q)
        be.solve()
        V = be.node_voltages()
        for i, d in enumerate(env.ders):
            v = V[env.der_nodes[i]]
            pq[i, 1] = 0.5 * pq[i, 1] + 0.5 * vv_curve(v.mean()) * d["S"]
            if d["type"] == "pv":
                pq[i, 0] = 0.5 * pq[i, 0] + 0.5 * env.next_p_avail(i) * vw_curve(v.max())
    if be.kind == "opendss":
        taps = be.get_taps()
        be.set_control_mode(False)
        dtap = np.clip(taps - env.tap, -16, 16)
    else:
        dtap = cmd["dtap"]
    be.set_taps(env.tap); be.set_caps(env.cap); env._push_ders()
    saved = env.d_tap
    env.d_tap = 32                            # RegControl may move several taps per interval
    out = env.step(dict(dtap=dtap, cap=cmd["cap"], pq=pq))
    env.d_tap = saved
    return out


def run_episode(env, ctrl, load_day, pv_day=None, record=False):
    env.set_native(getattr(ctrl, "native", False) and env.be.kind == "opendss")
    env.reset(load_day, pv_day)
    out = []
    Vtr = []
    for t in range(vvcenv.T):
        if isinstance(ctrl, ConventionalDelayed):
            r, c, done, info = run_conventional_delayed_step(env, ctrl)
        elif isinstance(ctrl, Conventional):
            r, c, done, info = run_conventional_step(env, ctrl)
        else:
            r, c, done, info = env.step(ctrl.act(env))
        info["r"] = r
        info["c"] = c
        out.append(info)
        if record:
            Vtr.append(env.V.copy())
    env.set_native(False)
    return out, (np.array(Vtr) if record else None)
