"""
backends.py -- power-flow back ends behind a common interface.

* DistFlowBackend : the balanced single-phase-equivalent backward/forward
  sweep of the V12 code (network.py), used for the synthetic 13-bus feeder.
* OpenDSSBackend  : the official unbalanced three-phase IEEE 34-node and
  123-node feeders solved by OpenDSS (OpenDSSDirect.py), with every
  per-phase node voltage exposed to the environment.

All powers are in p.u. on S_base (1 MVA for the OpenDSS feeders), positive
injection = generation.
"""
from __future__ import annotations
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


# =========================================================================
class DistFlowBackend:
    """Synthetic 13-bus feeder (single-phase equivalent)."""
    kind = "distflow"

    def __init__(self, spec):
        import sys
        sys.path.insert(0, HERE)
        import feeder_data  # V12 synthetic feeder data
        from network import RadialNetwork, Branch
        self.spec = spec
        self.net = feeder_data.build_network()
        self.net.v_slack = spec.get("v_slack", 1.0)
        k = spec.get("load_scale", 1.0)
        self.base_loads = {b: (p * k, q * k) for b, (p, q) in feeder_data.base_loads().items()}
        self.n_bus = self.net.n_bus
        self.node_names = [str(i) for i in range(1, self.n_bus)]
        self.node_bus = list(range(1, self.n_bus))
        self.n_nodes = len(self.node_names)
        self.reg_names = spec["regs"]               # list of child-bus ids (as str)
        self.cap_names = [c["name"] for c in spec["caps"]]
        self.caps = spec["caps"]
        self._tap = np.zeros(len(self.reg_names), int)
        self._cap = np.zeros(len(self.cap_names), int)
        self._der = {}
        self._mult = np.ones(3)
        self.p_base_load = sum(p for p, q in self.base_loads.values())

    def bus_nodes(self, bus):
        return [self.node_bus.index(int(bus))]

    def reg_node(self, i):
        return self.bus_nodes(self.reg_names[i])

    def set_loads(self, mult3):
        self._mult = np.asarray(mult3, float)

    def bus_load(self, bus):
        p, q = self.base_loads.get(int(bus), (0.0, 0.0))
        m = self._mult.mean()
        return p * m, q * m

    def set_der(self, name, bus, p, q, phases=None):
        self._der[name] = (int(bus), p, q)

    def set_taps(self, taps, step=0.00625):
        self._tap = np.asarray(taps, int)
        self._tap_step = step

    def get_taps(self):
        return self._tap.copy()

    def set_caps(self, states):
        self._cap = np.asarray(states, int)

    def reg_flow(self, i):
        b = int(self.reg_names[i])
        return self._Pb[b], self._Qb[b]

    def solve(self):
        n = self.n_bus
        p = np.zeros(n); q = np.zeros(n)
        m = self._mult.mean()
        for b, (p0, q0) in self.base_loads.items():
            p[b] += p0 * m; q[b] += q0 * m
        for c, s in zip(self.caps, self._cap):
            q[int(c["bus"])] -= s * c["kvar"]
        for b, pp, qq in self._der.values():
            p[b] -= pp; q[b] -= qq
        taps = {int(r): 1.0 + t * 0.00625 for r, t in zip(self.reg_names, self._tap)}
        V, Pb, Qb, it, conv = self.net.solve(p, q, taps)
        self._V = V; self._p, self._q = p, q
        self._Pb, self._Qb = Pb, Qb
        loss = 0.0
        for br in self.net.branches:
            Vp = max(V[br.parent], 1e-6)
            loss += br.r * (Pb[br.child] ** 2 + Qb[br.child] ** 2) / Vp ** 2
        self._loss = loss
        return conv

    def node_voltages(self):
        return self._V[1:].copy()

    def losses(self):
        return self._loss

    def substation_power(self):
        return float(self._p[1:].sum() + self._loss)


# =========================================================================
class OpenDSSBackend:
    kind = "opendss"

    def __init__(self, spec):
        import opendssdirect as dss
        self.dss = dss
        self.spec = spec
        self.s_base_kva = 1000.0
        self._compile()

    # ------------------------------------------------------------------
    def _compile(self):
        dss, sp = self.dss, self.spec
        dss.Text.Command("clear")
        dss.Text.Command(f'redirect "{os.path.join(DATA, sp["master"])}"')
        for c in sp.get("post_cmds", []):
            dss.Text.Command(c)
        dss.Text.Command(f'Set VoltageBases={sp["vbases"]}')
        dss.Text.Command("calcv")
        # --- parse base loads (per-phase multipliers) ---
        self.loads = []
        it = dss.Loads.First()
        while it:
            name = dss.Loads.Name()
            bus = dss.CktElement.BusNames()[0]
            parts = bus.split(".")
            ph = [int(x) for x in parts[1:] if x in ("1", "2", "3")] or [1, 2, 3]
            self.loads.append(dict(name=name, bus=parts[0].lower(), ph=ph,
                                   kw=dss.Loads.kW(), kvar=dss.Loads.kvar()))
            it = dss.Loads.Next()
        self.p_base_load = sum(l["kw"] for l in self.loads) / self.s_base_kva
        # --- DER elements: constant-PQ loads with negative consumption ---
        for d in sp["ders"]:
            ph = d.get("phases", 3)
            busstr = d["bus"] if ph == 3 else f'{d["bus"]}.{d["phase"]}'
            kv = d["kv"]
            dss.Text.Command(f'New Load.der_{d["name"]} bus1={busstr} phases={ph} kV={kv} '
                             f'model=1 kW=0 kvar=0 vminpu=0.5 vmaxpu=1.5 conn=wye')
        # --- regulators ---
        self.reg_names = [r["xf"] for r in sp["regs"]]
        self.reg_ctrls = [r.get("ctrl") for r in sp["regs"]]
        self.cap_names = [c["name"] for c in sp["caps"]]
        self.caps = sp["caps"]
        self.set_control_mode(native=False)
        dss.Solution.Solve()
        names = [n.lower() for n in dss.Circuit.AllNodeNames()]
        self.all_names = names
        excl = tuple(sp.get("exclude_prefix", ("sourcebus",)))
        self.mon_idx = np.array([i for i, n in enumerate(names) if not n.startswith(excl)])
        self.node_names = [names[i] for i in self.mon_idx]
        self.node_bus = [n.split(".")[0] for n in self.node_names]
        self.n_nodes = len(self.node_names)
        self._load_idx = {}
        for i, l in enumerate(self.loads):
            self._load_idx.setdefault(l["bus"], []).append(i)
        self._mult = np.ones(3)
        Wm = np.zeros((len(self.loads), 3))
        for i, l in enumerate(self.loads):
            Wm[i, [p - 1 for p in l["ph"]]] = 1.0 / len(l["ph"])
        self._Wm = Wm
        self._kw = np.array([l["kw"] for l in self.loads]); self._kvar = np.array([l["kvar"] for l in self.loads])
        self._lm = self._Wm @ self._mult

    def set_control_mode(self, native: bool):
        """native=True: OpenDSS RegControl active (conventional baseline)."""
        dss = self.dss
        self.native = native
        if native:
            dss.Text.Command("Set ControlMode=Static")
            dss.Text.Command("Set MaxControlIter=50")
            for c in self.reg_ctrls:
                if c:
                    dss.Text.Command(f"RegControl.{c}.enabled=yes")
        else:
            for c in self.reg_ctrls:
                if c:
                    dss.Text.Command(f"RegControl.{c}.enabled=no")
            dss.Text.Command("Set ControlMode=Off")

    # ------------------------------------------------------------------
    def bus_nodes(self, bus):
        bus = str(bus).lower()
        return [k for k, b in enumerate(self.node_bus) if b == bus]

    def reg_node(self, i):
        """Monitored node index of regulator i's regulated (secondary) phase(s)."""
        r = self.spec["regs"][i]
        out = []
        for nm in r["nodes"]:
            out.append(self.node_names.index(nm))
        return out

    def set_loads(self, mult3):
        self._mult = np.asarray(mult3, float)
        self._lm = self._Wm @ self._mult
        dss = self.dss
        kw = self._kw * self._lm; kv = self._kvar * self._lm
        for i, l in enumerate(self.loads):
            dss.Loads.Name(l["name"])
            dss.Loads.kW(float(kw[i]))
            dss.Loads.kvar(float(kv[i]))

    def bus_load(self, bus):
        p = q = 0.0
        for i in self._load_idx.get(str(bus).lower(), []):
            p += self._kw[i] * self._lm[i]; q += self._kvar[i] * self._lm[i]
        return p / self.s_base_kva, q / self.s_base_kva

    def set_der(self, name, bus, p, q, phases=None):
        dss = self.dss
        dss.Loads.Name(f"der_{name}")
        dss.Loads.kW(-p * self.s_base_kva)
        dss.Loads.kvar(-q * self.s_base_kva)

    def set_taps(self, taps, step=0.00625):
        dss = self.dss
        for name, t in zip(self.reg_names, taps):
            dss.Transformers.Name(name)
            dss.Transformers.Wdg(2)
            dss.Transformers.Tap(1.0 + int(t) * step)

    def get_taps(self, step=0.00625):
        dss = self.dss
        out = []
        for name in self.reg_names:
            dss.Transformers.Name(name)
            dss.Transformers.Wdg(2)
            out.append(int(round((dss.Transformers.Tap() - 1.0) / step)))
        return np.array(out)

    def reg_flow(self, i):
        """Active/reactive power through regulator i (its own CT/PT), p.u."""
        dss = self.dss
        dss.Circuit.SetActiveElement(f"Transformer.{self.reg_names[i]}")
        pw = np.asarray(dss.CktElement.Powers())
        nc = len(pw) // 4          # 2 terminals x (P,Q) per conductor
        p = pw[0:2 * nc:2].sum(); q = pw[1:2 * nc:2].sum()
        return p / self.s_base_kva, q / self.s_base_kva

    def set_caps(self, states):
        dss = self.dss
        for name, s in zip(self.cap_names, states):
            dss.Capacitors.Name(name)
            dss.Capacitors.States([int(s)] * len(dss.Capacitors.States()))

    def solve(self):
        self.dss.Solution.Solve()
        return bool(self.dss.Solution.Converged())

    def node_voltages(self):
        return np.asarray(self.dss.Circuit.AllBusMagPu())[self.mon_idx]

    def losses(self):
        return self.dss.Circuit.Losses()[0] / 1e3 / self.s_base_kva

    def substation_power(self):
        return -self.dss.Circuit.TotalPower()[0] / self.s_base_kva


def make_backend(spec):
    return DistFlowBackend(spec) if spec["backend"] == "distflow" else OpenDSSBackend(spec)
