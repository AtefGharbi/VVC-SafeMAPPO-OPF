"""
devices.py -- The four controllable device agents of Section 3.2.

Each class implements exactly one device model from the manuscript, plus the
*locally computable* part of the Section 4.4 safe action layer (device-bound
masks / projections for csoc and cinv -- see manuscript eq. (38)-(40)). The
voltage-sensitivity screen of Section 4.4 (eq. 41, approximate and per-agent)
is network-aware and lives in env.py instead, since it needs the agent's own
bus voltage from the most recent power-flow solve.

Every class exposes:
    reset()                    -- start-of-episode state
    apply_action(...)          -- consumes a raw actor action, applies the
                                   local device-bound projection, updates
                                   internal state, and returns the *applied*
                                   (feasible) action actually executed
    device_observation()       -- the o^device_i,t block of eq. (14)-(17)
"""

from __future__ import annotations
import numpy as np


# --------------------------------------------------------------------------
# 3.2.1 Voltage Regulator (On-Load Tap Changer) -- eq. (2)-(3)
# --------------------------------------------------------------------------
class RegulatorAgent:
    def __init__(self, bus: int, tap_min: int = -16, tap_max: int = 16,
                 tap_step_pu: float = 0.00625, n_tap_max: int = 24):
        self.bus = bus
        self.tap_min = tap_min
        self.tap_max = tap_max
        self.tap_step_pu = tap_step_pu
        self.n_tap_max = n_tap_max          # N^tap_max
        self.tap = 0                        # Tap_i,t
        self.n_tap_ops = 0                  # N^tap_i (cumulative this episode)

    def reset(self):
        self.tap = 0
        self.n_tap_ops = 0

    def turns_ratio(self) -> float:
        """a_ij(Tap_i,t) of eq. (2)."""
        return 1.0 + self.tap * self.tap_step_pu

    def safe_action_mask(self) -> dict[int, bool]:
        """Locally computable mask, eq. (38): feasible subset of {-1,0,+1}."""
        budget_left = self.n_tap_ops < self.n_tap_max
        return {
            -1: budget_left and self.tap > self.tap_min,
            0: True,
            1: budget_left and self.tap < self.tap_max,
        }

    def apply_action(self, a: int) -> int:
        """a in {-1,0,+1}; infeasible requests are projected to 'hold' (0)."""
        a = int(np.clip(a, -1, 1))
        if a != 0 and not self.safe_action_mask()[a]:
            a = 0
        if a != 0:
            self.tap = int(np.clip(self.tap + a, self.tap_min, self.tap_max))
            self.n_tap_ops += 1
        return a

    def device_observation(self) -> np.ndarray:
        """o^device_i,t = Tap_i,t, eq. (14)."""
        return np.array([self.tap], dtype=float)


# --------------------------------------------------------------------------
# 3.2.2 Shunt Capacitor Bank -- eq. (4)
# --------------------------------------------------------------------------
class CapacitorAgent:
    def __init__(self, bus: int, q_rated: float, n_cap_max: int = 24):
        self.bus = bus
        self.q_rated = q_rated              # Q^rated_i
        self.n_cap_max = n_cap_max          # N^cap_max
        self.state = 0                      # u^cap_i,t in {0,1}
        self.n_cap_ops = 0                  # N^cap_i

    def reset(self):
        self.state = 0
        self.n_cap_ops = 0

    def reactive_power(self) -> float:
        """Q^cap_i,t = u^cap_i,t * Q^rated_i, eq. (4)."""
        return self.state * self.q_rated

    def safe_action_mask(self) -> dict[int, bool]:
        """eq. (39): switching disallowed once the op budget is exhausted."""
        budget_left = self.n_cap_ops < self.n_cap_max
        other = 1 - self.state
        return {self.state: True, other: budget_left}

    def apply_action(self, a: int) -> int:
        """a in {0,1}: desired next state; projected to 'hold' if infeasible."""
        a = int(a)
        a = 1 if a >= 1 else 0
        if a != self.state and not self.safe_action_mask()[a]:
            a = self.state
        if a != self.state:
            self.n_cap_ops += 1
        self.state = a
        return a

    def device_observation(self) -> np.ndarray:
        """o^device_i,t = u^cap_i,t, eq. (15)."""
        return np.array([self.state], dtype=float)


# --------------------------------------------------------------------------
# 3.2.3 PV Smart Inverter -- eq. (5)-(6)
# --------------------------------------------------------------------------
class PVAgent:
    def __init__(self, bus: int, s_rated: float):
        self.bus = bus
        self.s_rated = s_rated              # S^PV_i
        self.p_avail = 0.0                  # P^avail_i,t, set exogenously each step
        self.kappa = 1.0                    # kappa_i,t in [0,1]
        self.q = 0.0                        # Q^PV_i,t

    def reset(self):
        self.kappa = 1.0
        self.q = 0.0

    def set_available_power(self, p_avail: float):
        self.p_avail = max(p_avail, 0.0)

    def active_power(self) -> float:
        """P^PV_i,t = kappa_i,t * P^avail_i,t, eq. (5)."""
        return self.kappa * self.p_avail

    def apply_action(self, kappa_cmd: float, q_cmd: float) -> tuple[float, float]:
        """
        kappa_cmd in [0,1], q_cmd unconstrained by the actor (Section 4.5);
        (P,Q) is then projected onto the apparent-power circle of eq. (6),
        analogous in spirit to the BESS/regulator/capacitor masks of eq.
        (38)-(40) but for a continuous action.
        """
        kappa_cmd = float(np.clip(kappa_cmd, 0.0, 1.0))
        p = kappa_cmd * self.p_avail
        q = float(q_cmd)
        s = float(np.hypot(p, q))
        if s > self.s_rated + 1e-12 and s > 1e-12:
            scale = self.s_rated / s
            p *= scale
            q *= scale
            kappa_cmd = (p / self.p_avail) if self.p_avail > 1e-9 else 0.0
        self.kappa, self.q = kappa_cmd, q
        return self.kappa, self.q

    def device_observation(self) -> np.ndarray:
        """o^device_i,t = [P^avail_i,t, Q^PV_i,t, headroom], eq. (16)."""
        headroom = self.s_rated - np.hypot(self.active_power(), self.q)
        return np.array([self.p_avail, self.q, headroom], dtype=float)


# --------------------------------------------------------------------------
# 3.2.4 Battery Energy Storage System -- eq. (7)-(8)
# --------------------------------------------------------------------------
class BESSAgent:
    def __init__(self, bus: int, s_rated: float, e_capacity: float,
                 p_ch_max: float, p_dis_max: float,
                 soc_min: float = 0.10, soc_max: float = 0.90,
                 eta_c: float = 0.95, eta_d: float = 0.95, soc_init: float = 0.50):
        self.bus = bus
        self.s_rated = s_rated
        self.e_capacity = e_capacity        # E_i
        self.p_ch_max = p_ch_max            # P^ch_i,max
        self.p_dis_max = p_dis_max          # P^dis_i,max
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.eta_c = eta_c
        self.eta_d = eta_d
        self.soc_init = soc_init
        self.soc = soc_init                 # SOC_i,t
        self.p = 0.0                        # P^BESS_i,t  (signed: + = discharge)
        self.q = 0.0                        # Q^BESS_i,t

    def reset(self):
        self.soc = self.soc_init
        self.p = 0.0
        self.q = 0.0

    def apply_action(self, p_cmd: float, q_cmd: float, dt: float) -> tuple[float, float]:
        """
        p_cmd: signed active-power request (+ = discharge, - = charge).
        q_cmd: reactive-power request.
        Applies, in order: the signed power-rating bound of eq. (8), a
        projection that keeps the *resulting* SOC within [SOC_min, SOC_max]
        (the locally computable csoc mask, eq. (40)), and a joint (P,Q)
        projection onto the apparent-power circle of eq. (8). SOC is then
        updated via the piecewise recursion of eq. (7).
        """
        p = float(np.clip(p_cmd, -self.p_ch_max, self.p_dis_max))

        # --- project so the resulting SOC cannot leave [soc_min, soc_max] ---
        if p >= 0:  # discharging: SOC falls
            p_max_before_soc_min = (self.soc - self.soc_min) * self.e_capacity * self.eta_d / dt
            p = min(p, max(p_max_before_soc_min, 0.0))
        else:       # charging: SOC rises
            p_max_charge_before_soc_max = (self.soc_max - self.soc) * self.e_capacity / (self.eta_c * dt)
            p = max(p, -max(p_max_charge_before_soc_max, 0.0))

        # --- joint apparent-power projection, eq. (8) ---
        q = float(q_cmd)
        s = float(np.hypot(p, q))
        if s > self.s_rated + 1e-12 and s > 1e-12:
            scale = self.s_rated / s
            p *= scale
            q *= scale

        # --- piecewise SOC recursion, eq. (7) ---
        if p >= 0:
            self.soc -= (dt / self.e_capacity) * (p / self.eta_d)
        else:
            self.soc -= (dt / self.e_capacity) * (self.eta_c * p)
        self.soc = float(np.clip(self.soc, self.soc_min, self.soc_max))

        self.p, self.q = p, q
        return self.p, self.q

    def device_observation(self) -> np.ndarray:
        """o^device_i,t = [SOC_i,t, P^BESS_i,t, Q^BESS_i,t], eq. (17)."""
        return np.array([self.soc, self.p, self.q], dtype=float)
