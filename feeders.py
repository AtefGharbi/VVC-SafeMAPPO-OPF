"""
feeders.py -- feeder + device specifications (single source of truth for the
paper's device tables).  Powers in p.u. on S_base = 1 MVA (OpenDSS feeders)
or on the synthetic feeder's own base.
"""

SYN13 = dict(
    name="syn13", backend="distflow", v_slack=1.0, load_scale=1.0,
    regs=["2"], tap_range=16, d_tap_max=1, n_tap_max=24,
    caps=[dict(name="cap_4", bus=4, kvar=0.03), dict(name="cap_10", bus=10, kvar=0.02)],
    cap_init=[0, 0], n_cap_max=8,
    ders=[
        dict(name="pv6", type="pv", bus=6, S=0.06),
        dict(name="pv9", type="pv", bus=9, S=0.05),
        dict(name="pv12", type="pv", bus=12, S=0.04),
        dict(name="b7", type="bess", bus=7, S=0.04, E=0.20, Pmax=0.03),
        dict(name="b11", type="bess", bus=11, S=0.03, E=0.15, Pmax=0.02),
    ],
    fd_step=1e-4,
)

IEEE34 = dict(
    name="ieee34", backend="opendss", master="ieee34/ieee34Mod1.dss",
    vbases="[69,24.9,4.16,0.48]",
    post_cmds=["Set tolerance=1e-7"],
    regs=[dict(xf=f"reg{b}{p}", ctrl=f"creg{b}{p}", nodes=[f"{bus}r.{k}"])
          for b, bus in ((1, "814"), (2, "852")) for p, k in (("a", 1), ("b", 2), ("c", 3))],
    tap_range=16, d_tap_max=1, n_tap_max=30,
    caps=[dict(name="c844", bus="844", kvar=0.30), dict(name="c848", bus="848", kvar=0.45)],
    cap_init=[1, 1], n_cap_max=8,
    ders=[
        dict(name="pv848", type="pv", bus="848", kv=24.9, S=0.50),
        dict(name="pv860", type="pv", bus="860", kv=24.9, S=0.30),
        dict(name="pv890", type="pv", bus="890", kv=4.16, S=0.06),
        dict(name="pv822", type="pv", bus="822", kv=14.376, S=0.10, phases=1, phase=1),
        dict(name="b844", type="bess", bus="844", kv=24.9, S=0.30, E=1.20, Pmax=0.30),
        dict(name="b830", type="bess", bus="830", kv=24.9, S=0.20, E=0.80, Pmax=0.20),
    ],
    fd_step=1e-2,
)

IEEE123 = dict(
    name="ieee123", backend="opendss", master="ieee123/IEEE123Master.dss",
    vbases="[4.16,0.48]",
    post_cmds=["Set tolerance=1e-7"],
    regs=[dict(xf="reg1a", ctrl="creg1a", nodes=["150r.1", "150r.2", "150r.3"]),
          dict(xf="reg2a", ctrl="creg2a", nodes=["9r.1"]),
          dict(xf="reg3a", ctrl="creg3a", nodes=["25r.1"]),
          dict(xf="reg3c", ctrl="creg3c", nodes=["25r.3"]),
          dict(xf="reg4a", ctrl="creg4a", nodes=["160r.1"]),
          dict(xf="reg4b", ctrl="creg4b", nodes=["160r.2"]),
          dict(xf="reg4c", ctrl="creg4c", nodes=["160r.3"])],
    tap_range=16, d_tap_max=1, n_tap_max=30,
    caps=[dict(name="c83", bus="83", kvar=0.60), dict(name="c88a", bus="88", kvar=0.05),
          dict(name="c90b", bus="90", kvar=0.05), dict(name="c92c", bus="92", kvar=0.05)],
    cap_init=[1, 1, 1, 1], n_cap_max=8,
    ders=[
        dict(name="pv35", type="pv", bus="35", kv=4.16, S=0.60),
        dict(name="pv48", type="pv", bus="48", kv=4.16, S=0.60),
        dict(name="pv65", type="pv", bus="65", kv=4.16, S=0.80),
        dict(name="pv76", type="pv", bus="76", kv=4.16, S=0.80),
        dict(name="pv101", type="pv", bus="101", kv=4.16, S=0.60),
        dict(name="pv108", type="pv", bus="108", kv=4.16, S=0.60),
        dict(name="pv300", type="pv", bus="300", kv=4.16, S=0.80),
        dict(name="pv450", type="pv", bus="450", kv=4.16, S=0.60),
        dict(name="b52", type="bess", bus="52", kv=4.16, S=0.30, E=1.20, Pmax=0.30),
        dict(name="b83", type="bess", bus="83", kv=4.16, S=0.30, E=1.20, Pmax=0.30),
        dict(name="b105", type="bess", bus="105", kv=4.16, S=0.30, E=1.20, Pmax=0.30),
    ],
    fd_step=1e-2,
)

# Model-error study (Section VI-I): the official IEEE 34 feeder with every line
# impedance scaled by an independent factor drawn from U(0.8, 1.2) (seed 20261220).
# Used as the controllers' (erroneous) model; the plant stays IEEE34.
import os as _os
_PERT = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data", "ieee34_pert_cmds.txt")
IEEE34_PERT = dict(IEEE34, name="ieee34_pert",
                   post_cmds=IEEE34["post_cmds"] + [l.strip() for l in open(_PERT) if l.strip()])

# Limited-observability study (Section VI-J): the official IEEE 34 feeder with each
# load's kW and kvar scaled by U(0.5, 1.5), renormalized so that every phase
# group keeps its nominal total (seed 20261221).  Used as the plant; an OPF
# without load metering assumes the nominal allocation (IEEE34).
_HET = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data", "ieee34_hetload_cmds.txt")
IEEE34_HETLOAD = dict(IEEE34, name="ieee34_hetload",
                      post_cmds=IEEE34["post_cmds"] + [l.strip() for l in open(_HET) if l.strip()])

FEEDERS = dict(syn13=SYN13, ieee34=IEEE34, ieee123=IEEE123, ieee34_pert=IEEE34_PERT,
               ieee34_hetload=IEEE34_HETLOAD)
