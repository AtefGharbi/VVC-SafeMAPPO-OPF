import os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"), exist_ok=True)
"""Diagnostic sequence for the IEEE 34-node voltage problem (reviewer item C):
uncontrolled profile, slack voltage, regulator settings/initial taps, per-phase
limits.  Original feeder (no DER), OpenDSS official data."""
import json
import numpy as np
import vvcenv
from backends import OpenDSSBackend
from feeders import IEEE34

spec = dict(IEEE34); spec["ders"] = []
be = OpenDSSBackend(spec)
rows = []
for lm in (0.3, 0.6, 0.8, 1.0, 1.2):
    for mode in ("neutral", "native"):
        be.set_control_mode(mode == "native")
        be.set_taps([0] * 6)
        be.set_loads([lm] * 3); be.solve()
        V = be.node_voltages()
        bad = (V < 0.95 - 1e-4) | (V > 1.05 + 1e-4)
        rows.append(dict(load=lm, mode=mode, taps=be.get_taps().tolist(), vmin=float(V.min()), vmax=float(V.max()),
                         n_viol=int(bad.sum()), n_nodes=len(V), worst=be.node_names[int(np.argmin(V))],
                         viol_nodes=[be.node_names[k] for k in np.where(bad)[0]]))
        print(rows[-1]["load"], mode, rows[-1]["taps"], "%.3f %.3f %d/%d" % (rows[-1]["vmin"], rows[-1]["vmax"], rows[-1]["n_viol"], len(V)), rows[-1]["worst"], rows[-1]["viol_nodes"][:8])
be.set_control_mode(False)
json.dump(rows, open("runs/diag_ieee34.json", "w"), indent=1)
