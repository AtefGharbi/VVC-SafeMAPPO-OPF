# VVC simulation environment -- Milestone 1

Code implementation of the manuscript's Sections 3.1-3.4 (network model, four
device models, Dec-POMDP formulation, constraint costs). This is the first of
several implementation milestones; **Safe MAPPO training (Section 4) and the
anomaly-aware resilience layer (Section 5) are not implemented yet.**

## Files

| File | Manuscript section | Contents |
|---|---|---|
| `network.py` | 3.1, eq. (1) | Radial branch-flow (DistFlow) solver, backward/forward sweep |
| `devices.py` | 3.2, eq. (2)-(8) | Regulator, capacitor, PV inverter, BESS -- each with its Section 4.4 local safe-action mask/projection |
| `feeder_data.py` | -- | A small **synthetic** 13-bus test feeder (NOT the IEEE 34-node feeder Section 7 uses) for development/testing |
| `env.py` | 3.3-3.4, eq. (9)-(32) | Dec-POMDP environment: global state, per-agent observations, joint action -> power-flow transition, reward, constraint costs |
| `test_env.py` | -- | 15 sanity checks against the equations; run with `python test_env.py` |

## What is verified right now

Running `python test_env.py` checks, among other things:
- the power-flow solver converges and reduces to a flat 1.0 pu profile with zero injection (correctness baseline)
- voltage sags monotonically with distance from the substation under load (physical sanity)
- the regulator's tap ratio moves voltage in the correct direction
- each device's **local** safe-action layer (Section 4.4) actually enforces its constraint pointwise: the regulator/capacitor switching budgets are respected, PV and BESS actions are projected onto their apparent-power circles, and BESS SOC provably never leaves `[soc_min, soc_max]` over a full random-policy episode (`c_soc` cost is exactly 0.0 at every step) -- which is precisely the "exact, not approximate" claim the manuscript's Section 4.4 makes about these constraints
- a full episode runs to completion with finite (non-NaN) observations throughout

## What is explicitly NOT in this milestone

- **Section 4's voltage-sensitivity screen** (the approximate, network-aware part of the safe action layer, eq. 41) -- not yet implemented; nothing currently prevents a network-wide voltage violation before it happens, only after it's measured (it still shows up correctly in `c_V`/`J_C`, but isn't screened pre-emptively).
- **Safe MAPPO itself** (Algorithm 1: actors, centralized critic, PPO/Lagrangian training) -- `env.py` exposes exactly the interface (`reset`, `step`, `get_global_state`) that Algorithm 1 needs, but no learning happens yet; the rollout in `test_env.py` uses a random policy.
- **Section 5's resilience layer** -- the neighbor observation term `o_Ni,t` in `env._observation_for` is a placeholder empty array. The communication graph, degradation model, physics-based residual, and credibility weighting are a separate module to be built next, wrapping this environment rather than modifying it.
- **Real IEEE feeder data** -- `feeder_data.py` is a small synthetic 13-bus feeder for development speed, structurally similar to what Section 7 describes but not sourced from the actual IEEE 34-node/123-node test cases. Swapping in real feeder data means writing a new `feeder_data.py`-shaped module; nothing else in `network.py`/`devices.py`/`env.py` should need to change, since they only depend on the `Branch` list and device bus placements.
- **Load/PV data** -- `env.py`'s daily shape functions are simple synthetic sinusoids, not the real load/irradiance data Section 6 specifies.

## Suggested next milestone

Build the Safe MAPPO actors + centralized critic (Section 4.1-4.3) against
this environment's existing `reset()`/`step()`/`get_global_state()`
interface, starting with plain (unconstrained) MAPPO to confirm the policy
can learn *something* sensible before adding the Lagrangian and masking
machinery on top.
