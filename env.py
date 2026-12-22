"""
env.py -- The Dec-POMDP environment of Section 3.3, wrapping the branch-flow
network (network.py) and the four device models (devices.py).

Implements:
    - global state s_t                              eq. (9)   [get_global_state]
    - per-agent local observation o_i,t              eq. (12)-(17)
      * NOTE: the neighbor term o_Ni,t of eq. (12) is currently a placeholder.
        Section 5's communication graph / degradation / anomaly-aware
        resilience layer (which is what actually populates and protects
        o_Ni,t) is a separate module, not yet built -- this first milestone
        is single-agent-observable-state-only, i.e. Sections 3.1-3.4 and the
        *locally computable* part of Section 4.4. It is flagged here rather
        than silently stubbed, consistent with the manuscript's own framing.
    - joint action -> branch-flow transition          Section 3.3, "Actions"
    - reward r_t                                       eq. (22)-(28)
    - constraint costs c_V, c_soc, c_inv                eq. (30)-(32)

This is a from-scratch, paper-matching implementation, not a wrapper around
an existing RL power-systems benchmark, so that every quantity can be traced
back to a specific numbered equation in the manuscript.
"""

from __future__ import annotations
import numpy as np

from network import RadialNetwork
from devices import RegulatorAgent, CapacitorAgent, PVAgent, BESSAgent
import feeder_data


# Voltage limits (Section 3.4 / the original proposal's stated operating band)
V_MIN, V_MAX = 0.95, 1.05
DT = 1.0  # control-interval length used in the BESS SOC recursion, eq. (7)

# Reward weights (Section 3.3: "not fixed a priori"; these are placeholder
# defaults pending the dedicated sensitivity study of Section 7, NOT a
# result of any tuning process).
DEFAULT_WEIGHTS = dict(
    w_V=1.0, w_L=1.0, w_S=0.1, w_C=50.0, w_curt=0.5, w_soc=50.0, alpha_switch=1.0,
)


class VVCEnv:
    def __init__(self, weights: dict | None = None, episode_len: int = 96,
                 seed: int | None = None):
        self.net: RadialNetwork = feeder_data.build_network()
        self.regs, self.caps, self.pv, self.bess = feeder_data.build_devices()
        self.base_loads = feeder_data.base_loads()
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)

        self.agent_ids = (
            list(self.regs) + list(self.caps) + list(self.pv) + list(self.bess)
        )
        self.t = 0
        self._V = np.ones(self.net.n_bus)
        self._P_branch, self._Q_branch = {}, {}

    # ------------------------------------------------------------------
    # exogenous profiles (synthetic; Section 6 will substitute real data)
    # ------------------------------------------------------------------
    def _load_scale(self, t: int) -> float:
        """Smooth daily load shape in [0.4, 1.0], peaking mid-day/evening."""
        frac = (t % self.episode_len) / self.episode_len
        return 0.6 + 0.4 * np.sin(np.pi * frac) ** 2

    def _pv_scale(self, t: int) -> float:
        """Smooth daylight-only irradiance shape in [0, 1]."""
        frac = (t % self.episode_len) / self.episode_len
        return max(0.0, np.sin(np.pi * frac)) ** 2

    # ------------------------------------------------------------------
    def reset(self):
        self.t = 0
        for d in (self.regs, self.caps, self.pv, self.bess):
            for agent in d.values():
                agent.reset()
        self._update_pv_availability()
        self._run_power_flow()
        return self._get_all_observations()

    def _update_pv_availability(self):
        scale = self._pv_scale(self.t)
        noise = self.rng.normal(1.0, 0.03)
        for agent in self.pv.values():
            agent.set_available_power(max(agent.s_rated * scale * noise, 0.0))

    # ------------------------------------------------------------------
    def _bus_injections(self):
        """Net (p, q) injection at every bus: load minus DER generation."""
        p = np.zeros(self.net.n_bus)
        q = np.zeros(self.net.n_bus)
        load_scale = self._load_scale(self.t)
        for bus, (p0, q0) in self.base_loads.items():
            p[bus] += p0 * load_scale
            q[bus] += q0 * load_scale
        for agent in self.caps.values():
            q[agent.bus] -= agent.reactive_power()          # capacitor injects Q
        for agent in self.pv.values():
            p[agent.bus] -= agent.active_power()             # PV injects P
            q[agent.bus] -= agent.q
        for agent in self.bess.values():
            p[agent.bus] -= agent.p                           # discharge injects P
            q[agent.bus] -= agent.q
        return p, q

    def _run_power_flow(self):
        p, q = self._bus_injections()
        tap_ratios = {a.bus: a.turns_ratio() for a in self.regs.values()}
        V, P_branch, Q_branch, n_iter, converged = self.net.solve(p, q, tap_ratios)
        if not converged:
            raise RuntimeError(f"power flow did not converge in {n_iter} iterations")
        self._V, self._P_branch, self._Q_branch = V, P_branch, Q_branch
        self._p_inj, self._q_inj = p, q
        return V

    # ------------------------------------------------------------------
    def step(self, actions: dict):
        """
        actions: {agent_id: raw_action}
            regulator agent_id -> int in {-1,0,1}
            capacitor agent_id -> int in {0,1}
            PV agent_id        -> (kappa_cmd, q_cmd)
            BESS agent_id      -> (p_cmd, q_cmd)

        Returns (observations, reward, costs, done, info) -- Gym-style but
        with an explicit `costs` dict alongside `reward`, matching the
        constrained-MDP formulation of Section 3.4 (reward vs. cost signals
        are genuinely separate channels, not folded into one scalar, so a
        Lagrangian-constrained learner (Section 4.3) can consume them
        independently).
        """
        n_tap_changes = 0
        n_cap_changes = 0

        for aid, agent in self.regs.items():
            a = agent.apply_action(actions[aid])
            n_tap_changes += int(a != 0)
        for aid, agent in self.caps.items():
            prev = agent.state
            agent.apply_action(actions[aid])
            n_cap_changes += int(agent.state != prev)
        for aid, agent in self.pv.items():
            kappa_cmd, q_cmd = actions[aid]
            agent.apply_action(kappa_cmd, q_cmd)
        for aid, agent in self.bess.items():
            p_cmd, q_cmd = actions[aid]
            agent.apply_action(p_cmd, q_cmd, DT)

        self.t += 1
        self._update_pv_availability()
        V = self._run_power_flow()

        reward, costs, breakdown = self._compute_reward_and_costs(
            V, n_tap_changes, n_cap_changes
        )
        done = self.t >= self.episode_len
        obs = self._get_all_observations()
        info = {"voltage": V.copy(), "breakdown": breakdown, "t": self.t}
        return obs, reward, costs, done, info

    # ------------------------------------------------------------------
    def _compute_reward_and_costs(self, V, n_tap_changes, n_cap_changes):
        w = self.weights

        J_V = float(np.sum(np.abs(V - 1.0)))                                    # eq. (23)
        J_L = float(self.net.total_losses(
            self._p_inj, self._q_inj,
            {a.bus: a.turns_ratio() for a in self.regs.values()}))              # eq. (24)
        J_S = n_tap_changes + w["alpha_switch"] * n_cap_changes                 # eq. (25)
        J_C = float(np.sum(np.maximum(0.0, V - V_MAX) + np.maximum(0.0, V_MIN - V)))  # eq. (26)
        J_curt = float(sum((1.0 - a.kappa) * a.p_avail for a in self.pv.values()))     # eq. (27)
        J_soc = float(sum(
            max(0.0, a.soc_min - a.soc) + max(0.0, a.soc - a.soc_max)
            for a in self.bess.values()))                                        # eq. (28)

        reward = -(w["w_V"] * J_V + w["w_L"] * J_L + w["w_S"] * J_S
                   + w["w_C"] * J_C + w["w_curt"] * J_curt + w["w_soc"] * J_soc)  # eq. (22)

        c_V = J_C                                                                # eq. (30)
        c_soc = J_soc                                                            # eq. (31)
        c_inv = 0.0                                                              # eq. (32)
        for a in self.pv.values():
            s = np.hypot(a.active_power(), a.q)
            c_inv += max(0.0, s - a.s_rated)
        for a in self.bess.values():
            s = np.hypot(a.p, a.q)
            c_inv += max(0.0, s - a.s_rated)

        costs = {"c_V": c_V, "c_soc": c_soc, "c_inv": c_inv}
        breakdown = {"J_V": J_V, "J_L": J_L, "J_S": J_S, "J_C": J_C,
                     "J_curt": J_curt, "J_soc": J_soc}
        return reward, costs, breakdown

    # ------------------------------------------------------------------
    def _get_all_observations(self) -> dict:
        obs = {}
        for aid, agent in self.regs.items():
            obs[aid] = self._observation_for(agent)
        for aid, agent in self.caps.items():
            obs[aid] = self._observation_for(agent)
        for aid, agent in self.pv.items():
            obs[aid] = self._observation_for(agent)
        for aid, agent in self.bess.items():
            obs[aid] = self._observation_for(agent)
        return obs

    def _observation_for(self, agent) -> np.ndarray:
        """o_i,t = [o^common_i,t, o^device_i,t, o_Ni,t], eq. (12)-(17)."""
        bus = agent.bus
        V_i = self._V[bus]
        P_i = self._p_inj[bus]
        Q_i = self._q_inj[bus]
        a_prev = 0.0  # placeholder for a_i,t-1 (last action encoding)
        o_common = np.array([V_i, P_i, Q_i, a_prev], dtype=float)               # eq. (13)
        o_device = agent.device_observation()                                    # eq. (14)-(17)
        o_neighbors = np.array([])  # placeholder -- see module docstring (Section 5 not yet wired in)
        return np.concatenate([o_common, o_device, o_neighbors])

    # ------------------------------------------------------------------
    def get_global_state(self) -> dict:
        """s_t of eq. (9); used only by the centralized critic (Section 4.1)."""
        return {
            "V": self._V.copy(),
            "P": self._p_inj.copy(),
            "Q": self._q_inj.copy(),
            "P_PV": np.array([a.active_power() for a in self.pv.values()]),
            "SOC": np.array([a.soc for a in self.bess.values()]),
            "Tap": np.array([a.tap for a in self.regs.values()]),
            "Cap": np.array([a.state for a in self.caps.values()]),
        }
