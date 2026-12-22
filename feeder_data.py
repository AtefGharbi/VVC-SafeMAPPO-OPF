"""
feeder_data.py -- A small synthetic 13-bus radial feeder for development and
unit testing of the environment.

This is NOT the IEEE 34-node feeder the manuscript uses for the direct
historical comparison with [1] in Section 7 -- building that properly means
sourcing and validating the official IEEE conductor/impedance/load data,
which belongs to the Section 6/7 implementation work, not this first
milestone. This synthetic feeder exists only to exercise network.py and
devices.py end-to-end with a topology and device mix (1 regulator, 2
capacitors, 3 PV inverters, 2 BESS) that has the same *structure* the paper
describes, so the code can be validated now and pointed at real feeder data
later without changing its interface.

Topology (bus 0 = substation):

        0
        |
        1 --- 5 --- 6 --- 7
        |
        2 --- 8 --- 9 --- 10
        |
        3 --- 11 --- 12
        |
        4

Branch (1,2) carries the voltage regulator.
"""

from network import Branch, RadialNetwork
from devices import RegulatorAgent, CapacitorAgent, PVAgent, BESSAgent

N_BUS = 13

# (parent, child, r_pu, x_pu) -- illustrative per-unit line impedances
_BRANCH_DATA = [
    (0, 1, 0.010, 0.008),
    (1, 2, 0.005, 0.004),   # regulator branch (near-zero extra impedance)
    (2, 3, 0.015, 0.012),
    (3, 4, 0.020, 0.015),
    (1, 5, 0.018, 0.014),
    (5, 6, 0.020, 0.016),
    (6, 7, 0.025, 0.018),
    (2, 8, 0.016, 0.013),
    (8, 9, 0.020, 0.015),
    (9, 10, 0.022, 0.017),
    (3, 11, 0.017, 0.013),
    (11, 12, 0.021, 0.016),
]

REGULATOR_CHILD_BUS = 2  # the branch (1 -> 2) carries the regulator

# Nominal peak load at each bus (P_pu, Q_pu); buses without an entry have no load.
_LOADS = {
    2: (0.06, 0.02),
    3: (0.08, 0.03),
    4: (0.05, 0.02),
    6: (0.07, 0.025),
    7: (0.05, 0.02),
    9: (0.06, 0.02),
    10: (0.04, 0.015),
    12: (0.05, 0.02),
}


def build_network() -> RadialNetwork:
    branches = [Branch(p, c, r, x) for (p, c, r, x) in _BRANCH_DATA]
    return RadialNetwork(N_BUS, branches, v_slack=1.0)


def build_devices():
    """Returns dicts keyed by a stable agent id -> agent instance."""
    regulators = {
        "reg_2": RegulatorAgent(bus=REGULATOR_CHILD_BUS, tap_min=-16, tap_max=16,
                                 tap_step_pu=0.00625, n_tap_max=24),
    }
    capacitors = {
        "cap_4": CapacitorAgent(bus=4, q_rated=0.03, n_cap_max=24),
        "cap_10": CapacitorAgent(bus=10, q_rated=0.02, n_cap_max=24),
    }
    pv = {
        "pv_6": PVAgent(bus=6, s_rated=0.06),
        "pv_9": PVAgent(bus=9, s_rated=0.05),
        "pv_12": PVAgent(bus=12, s_rated=0.04),
    }
    bess = {
        "bess_7": BESSAgent(bus=7, s_rated=0.04, e_capacity=0.20,
                             p_ch_max=0.03, p_dis_max=0.03),
        "bess_11": BESSAgent(bus=11, s_rated=0.03, e_capacity=0.15,
                              p_ch_max=0.02, p_dis_max=0.02),
    }
    return regulators, capacitors, pv, bess


def base_loads() -> dict[int, tuple[float, float]]:
    return dict(_LOADS)
