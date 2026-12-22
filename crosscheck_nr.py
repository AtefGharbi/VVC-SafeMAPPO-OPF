"""Independent polar Newton-Raphson power flow (bus admittance matrix) used to
cross-check the DistFlow backward/forward sweep on the synthetic 13-bus
feeder (shares no code with legacy/network.py)."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feeder_data
from network import RadialNetwork


def newton_raphson(n, branches, p_load, q_load, taps, v0=1.0, tol=1e-12, maxit=30, receiving=False):
    Y = np.zeros((n, n), complex)
    for (i, j, r, x) in branches:
        y = 1 / complex(r, x)
        a = taps.get(j, 1.0)
        if not receiving:             # ideal transformer at sending end: Vi' = a Vi
            Y[i, i] += y * a * a; Y[j, j] += y
            Y[i, j] -= y * a; Y[j, i] -= y * a
        else:                         # ideal transformer at receiving end: Vj = a Vj'
            Y[i, i] += y; Y[j, j] += y / (a * a)
            Y[i, j] -= y / a; Y[j, i] -= y / a
    V = np.ones(n); th = np.zeros(n)
    pq = np.arange(1, n)
    Psp = -p_load[pq]; Qsp = -q_load[pq]
    for it in range(maxit):
        Vc = V * np.exp(1j * th)
        S = Vc * np.conj(Y @ Vc)
        mis = np.r_[Psp - S.real[pq], Qsp - S.imag[pq]]
        if np.abs(mis).max() < tol:
            return V, it
        J = np.zeros((2 * len(pq), 2 * len(pq)))
        h = 1e-7
        for k, b in enumerate(np.r_[pq, pq]):
            th2, V2 = th.copy(), V.copy()
            if k < len(pq): th2[b] += h
            else: V2[b] += h
            Vc2 = V2 * np.exp(1j * th2); S2 = Vc2 * np.conj(Y @ Vc2)
            J[:, k] = -(np.r_[S2.real[pq], S2.imag[pq]] - S.real[pq].tolist() + [0] * 0 - np.r_[S.real[pq], S.imag[pq]] + np.r_[S.real[pq], S.imag[pq]]) / h if False else \
                (np.r_[S2.real[pq], S2.imag[pq]] - np.r_[S.real[pq], S.imag[pq]]) / h
        dx = np.linalg.solve(J, mis)
        th[pq] += dx[:len(pq)]; V[pq] += dx[len(pq):]
    return V, maxit


if __name__ == "__main__":
    import os
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"), exist_ok=True)
    net = feeder_data.build_network()
    br = [(b.parent, b.child, b.r, b.x) for b in net.branches]
    loads = feeder_data.base_loads()
    regs, caps, pv, bess = feeder_data.build_devices()
    n = net.n_bus
    def inj(lm=1.0, pvf=0.0, capon=False, bess_p=0.0):
        p = np.zeros(n); q = np.zeros(n)
        for b, (p0, q0) in loads.items(): p[b] += p0 * lm; q[b] += q0 * lm
        for a in pv.values(): p[a.bus] -= pvf * a.s_rated
        if capon:
            for a in caps.values(): q[a.bus] -= a.q_rated
        for a in bess.values(): p[a.bus] -= bess_p * a.p_dis_max
        return p, q
    scen = {"Light load (30%)": inj(0.3), "Nominal load (100%)": inj(1.0), "Heavy load (150%)": inj(1.5),
            "High PV (100% load, full PV)": inj(1.0, 1.0), "Capacitors switched on": inj(1.0, capon=True),
            "BESS discharging": inj(1.0, bess_p=1.0), "BESS charging": inj(1.0, bess_p=-1.0),
            "Regulator tap +8": inj(1.0)}
    out = {}
    for k, (p, q) in scen.items():
        taps = {2: 1 + 8 * 0.00625} if "tap" in k else {}
        Vd, *_r = net.solve(p, q, taps); itd = _r[2]
        Vn, itn = newton_raphson(n, br, p, q, taps)
        out[k] = dict(maxdiff=float(np.abs(Vd - Vn).max()), it_df=int(itd), it_nr=int(itn))
        print(f"{k:32s} max|dV| {out[k]['maxdiff']:.1e}  iters {itd}/{itn}")
        if taps:
            Vr, itr = newton_raphson(n, br, p, q, taps, receiving=True)
            out[k + " (receiving-end NR model)"] = dict(maxdiff=float(np.abs(Vd - Vr).max()), it_df=int(itd), it_nr=int(itr))
            print(f"{k + ' (recv-end NR)':32s} max|dV| {np.abs(Vd - Vr).max():.1e}  iters {itd}/{itr}")
    json.dump(out, open("runs/crosscheck_nr.json", "w"), indent=1)
