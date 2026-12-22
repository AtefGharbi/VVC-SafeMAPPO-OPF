"""
network.py -- Radial distribution network / branch-flow (DistFlow) model.

Implements Section 3.1 of the manuscript:
    - graph G = (N, E) of buses and branches
    - branch-flow relation, eq. (1):
          V_j^2 = V_i^2 - 2(r_ij P_ij + x_ij Q_ij) + z_ij^2 (P_ij^2+Q_ij^2)/V_i^2
    - nodal power-balance via an iterative backward/forward sweep
      (the same family of solver referenced for [1] and [9] in the paper:
       Baran & Wu [24]; Farivar & Low [25]).

All quantities are per-unit on a single (line-to-neutral-equivalent) base;
this is the balanced, single-phase-equivalent core of eq. (1). The paper's
per-phase extension for unbalanced feeders (Section 3.1, closing paragraph)
is not implemented here -- it is noted in the paper as future experimental
work and is out of scope for this first environment milestone.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Branch:
    parent: int   # bus i  (sending end)
    child: int    # bus j  (receiving end)
    r: float      # r_ij, per-unit resistance
    x: float      # x_ij, per-unit reactance


class RadialNetwork:
    """
    A radial (tree-structured) distribution feeder solved with the DistFlow
    backward/forward sweep.

    Bus 0 is always the substation / slack bus (fixed voltage magnitude).
    Every other bus has exactly one parent branch, so the network is a tree
    rooted at bus 0 -- matching the topology of the IEEE 34-node feeder used
    as the direct comparison point with [1] (Section 7, not in this excerpt).
    """

    def __init__(self, n_bus: int, branches: list[Branch],
                 v_slack: float = 1.0, tol: float = 1e-9, max_iter: int = 100):
        self.n_bus = n_bus
        self.branches = branches
        self.v_slack = v_slack
        self.tol = tol
        self.max_iter = max_iter

        self.parent_of = {0: None}
        self.parent_branch: dict[int, Branch] = {}
        self.children_of = {i: [] for i in range(n_bus)}
        for br in branches:
            self.parent_of[br.child] = br.parent
            self.parent_branch[br.child] = br
            self.children_of[br.parent].append(br.child)

        # sanity: exactly one path from every bus back to the root (tree)
        assert set(self.parent_of.keys()) | set(self.children_of[0]) or n_bus == 1
        self.topo_order = self._bfs_order()
        assert len(self.topo_order) == n_bus, (
            "branch list does not form a single tree spanning all buses"
        )

    def _bfs_order(self) -> list[int]:
        order = [0]
        frontier = [0]
        while frontier:
            nxt = []
            for b in frontier:
                for c in self.children_of[b]:
                    order.append(c)
                    nxt.append(c)
            frontier = nxt
        return order

    def solve(self, p_inj: np.ndarray, q_inj: np.ndarray,
              tap_ratios: dict[int, float] | None = None):
        """
        p_inj, q_inj: length-n_bus arrays, net injection at each bus in per
        unit (positive = net consumption, negative = net generation). Bus 0's
        entries are ignored (slack absorbs/supplies whatever is needed).

        tap_ratios: optional {child_bus: a_ij} for branches that carry a
        voltage regulator (Section 3.2.1, eq. 2). When given for a branch,
        the branch-flow relation eq. (1) is generalized to
            V_j^2 = a_ij^2 * [ V_i^2 - 2(r_ij P_ij + x_ij Q_ij)
                                + z_ij^2 (P_ij^2+Q_ij^2)/V_i^2 ],
        which reduces to eq. (1) when a_ij=1 (an ordinary line) and to the
        regulator's ideal-transformer relation eq. (2) when r_ij=x_ij=0.

        Returns
        -------
        V         : (n_bus,) voltage magnitude, per-unit
        P_branch  : dict child_bus -> active power flow on its parent branch
        Q_branch  : dict child_bus -> reactive power flow on its parent branch
        n_iter    : iterations used
        converged : bool
        """
        tap_ratios = tap_ratios or {}
        n = self.n_bus
        V = np.full(n, self.v_slack, dtype=float)
        P_branch = {j: 0.0 for j in range(1, n)}
        Q_branch = {j: 0.0 for j in range(1, n)}

        converged = False
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            V_prev = V.copy()

            # ---- backward sweep (leaves -> root): aggregate power + losses ----
            for b in reversed(self.topo_order):
                p_total = p_inj[b]
                q_total = q_inj[b]
                for c in self.children_of[b]:
                    p_total += P_branch[c]
                    q_total += Q_branch[c]
                if b != 0:
                    br = self.parent_branch[b]
                    Vp = max(V[br.parent], 1e-6)
                    s2 = p_total ** 2 + q_total ** 2
                    P_branch[b] = p_total + br.r * s2 / (Vp ** 2)
                    Q_branch[b] = q_total + br.x * s2 / (Vp ** 2)

            # ---- forward sweep (root -> leaves): update voltages, eq. (1) ----
            V[0] = self.v_slack
            for b in self.topo_order:
                if b == 0:
                    continue
                br = self.parent_branch[b]
                Vp2 = V[br.parent] ** 2
                Pij, Qij = P_branch[b], Q_branch[b]
                z2 = br.r ** 2 + br.x ** 2
                Vb2 = Vp2 - 2 * (br.r * Pij + br.x * Qij) + z2 * (Pij ** 2 + Qij ** 2) / max(Vp2, 1e-9)
                a = tap_ratios.get(b, 1.0)
                V[b] = a * np.sqrt(max(Vb2, 1e-9))

            if np.max(np.abs(V - V_prev)) < self.tol:
                converged = True
                break

        return V, P_branch, Q_branch, n_iter, converged

    def total_losses(self, p_inj: np.ndarray, q_inj: np.ndarray,
                      tap_ratios: dict[int, float] | None = None) -> float:
        """P^loss_t of eq. (24): total active-power loss over all branches."""
        V, P_branch, Q_branch, *_ = self.solve(p_inj, q_inj, tap_ratios)
        loss = 0.0
        for br in self.branches:
            Vp = max(V[br.parent], 1e-6)
            Pij, Qij = P_branch[br.child], Q_branch[br.child]
            loss += br.r * (Pij ** 2 + Qij ** 2) / (Vp ** 2)
        return loss
