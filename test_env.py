"""
test_env.py -- Sanity checks for network.py, devices.py, and env.py.

Not a full unit-test suite (that belongs with the eventual code release
alongside the paper, Section 6's reproducibility package) -- this is a
first-pass validation that the equations were actually implemented
correctly, run directly with `python test_env.py`.
"""
import numpy as np
import feeder_data
from network import Branch, RadialNetwork
from devices import RegulatorAgent, CapacitorAgent, PVAgent, BESSAgent
from env import VVCEnv, V_MIN, V_MAX

PASS = "PASS"
FAIL = "FAIL"


def check(name, cond):
    print(f"[{PASS if cond else FAIL}] {name}")
    if not cond:
        raise AssertionError(name)


# --------------------------------------------------------------------
print("=== 1. Network solver sanity checks ===")
net = feeder_data.build_network()

# 1a. No load anywhere -> flat 1.0 pu voltage profile everywhere
p0 = np.zeros(net.n_bus)
q0 = np.zeros(net.n_bus)
V, Pb, Qb, n_iter, conv = net.solve(p0, q0)
check("zero-injection network converges", conv)
check("zero-injection network is flat at 1.0 pu", np.allclose(V, 1.0, atol=1e-9))

# 1b. With real loads (no DERs), voltage should sag monotonically with
# distance from the substation along the deepest branch (1 -> 2 -> 3 -> 4)
loads = feeder_data.base_loads()
p = np.zeros(net.n_bus)
q = np.zeros(net.n_bus)
for bus, (pl, ql) in loads.items():
    p[bus] = pl
    q[bus] = ql
V, Pb, Qb, n_iter, conv = net.solve(p, q)
check("loaded network converges", conv)
chain = [0, 1, 2, 3, 4]
sags_monotonically = all(V[chain[i]] >= V[chain[i + 1]] - 1e-9 for i in range(len(chain) - 1))
check("voltage sags monotonically 0->1->2->3->4 under load", sags_monotonically)
check("all voltages within a sane band under nominal load", np.all((V > 0.90) & (V <= 1.0001)))
print(f"    V[0..4] = {np.round(V[:5], 5)}   (n_iter={n_iter})")

# 1c. Regulator tap ratio moves downstream voltage in the expected direction
reg = RegulatorAgent(bus=2)
reg.tap = 10  # boost
tap_ratios = {2: reg.turns_ratio()}
V_boost, *_ = net.solve(p, q, tap_ratios)
reg.tap = -10  # buck
tap_ratios = {2: reg.turns_ratio()}
V_buck, *_ = net.solve(p, q, tap_ratios)
check("positive tap raises downstream voltage vs. negative tap",
      V_boost[2] > V_buck[2])
print(f"    V[2] buck={V_buck[2]:.5f}  nominal_tap0={None}  boost={V_boost[2]:.5f}")


# --------------------------------------------------------------------
print("\n=== 2. Device model sanity checks ===")

# 2a. Regulator tap-budget mask (tap range wide enough that the switching
# budget, not the physical tap bound, is the binding constraint here)
r = RegulatorAgent(bus=1, tap_min=-10, tap_max=10, n_tap_max=3)
seq = [1, 1, 1, 1]  # 4th should be rejected (budget exhausted after 3 ops)
applied = [r.apply_action(a) for a in seq]
check("regulator stops applying tap changes once N^tap_max is hit",
      applied == [1, 1, 1, 0] and r.tap == 3)

# 2b. Capacitor switching-budget mask
c = CapacitorAgent(bus=3, q_rated=0.05, n_cap_max=2)
seq = [1, 0, 1, 0, 1]  # alternate; only first 2 switches allowed
states = [c.apply_action(a) for a in seq]
check("capacitor stops switching once N^cap_max is hit",
      c.n_cap_ops == 2)

# 2c. PV apparent-power projection (eq. 6)
pv = PVAgent(bus=5, s_rated=0.05)
pv.set_available_power(0.05)
kappa, q = pv.apply_action(kappa_cmd=1.0, q_cmd=0.10)  # request exceeds S_rated
s = np.hypot(pv.active_power(), pv.q)
check("PV (P,Q) is projected onto the apparent-power circle",
      abs(s - pv.s_rated) < 1e-6)

# 2d. BESS SOC recursion + bound projection (eq. 7-8)
b = BESSAgent(bus=6, s_rated=0.05, e_capacity=0.10, p_ch_max=0.05, p_dis_max=0.05,
              soc_min=0.2, soc_max=0.8, soc_init=0.21)
# request a large discharge that would push SOC below soc_min -> must be clipped
b.apply_action(p_cmd=0.05, q_cmd=0.0, dt=1.0)
check("BESS discharge is projected so SOC does not undercut soc_min",
      b.soc >= b.soc_min - 1e-9)
b2 = BESSAgent(bus=7, s_rated=0.05, e_capacity=0.10, p_ch_max=0.05, p_dis_max=0.05,
               soc_min=0.2, soc_max=0.8, soc_init=0.79)
b2.apply_action(p_cmd=-0.05, q_cmd=0.0, dt=1.0)  # large charge request
check("BESS charge is projected so SOC does not exceed soc_max",
      b2.soc <= b2.soc_max + 1e-9)
check("BESS charge/discharge exclusivity holds (single signed P, no dual vars)",
      not hasattr(b, "p_charge") and not hasattr(b, "p_discharge"))


# --------------------------------------------------------------------
print("\n=== 3. Full environment rollout ===")
env = VVCEnv(episode_len=48, seed=0)
obs = env.reset()
check("reset() returns an observation for every agent",
      set(obs.keys()) == set(env.agent_ids))

rng = np.random.default_rng(1)
total_reward = 0.0
max_abs_soc_violation = 0.0
max_voltage = -np.inf
min_voltage = np.inf
n_steps = 0

done = False
while not done:
    actions = {}
    for aid in env.regs:
        actions[aid] = int(rng.choice([-1, 0, 0, 0, 1]))     # mostly hold
    for aid in env.caps:
        actions[aid] = int(rng.choice([0, 1]))
    for aid in env.pv:
        actions[aid] = (float(rng.uniform(0.8, 1.0)), float(rng.uniform(-0.01, 0.01)))
    for aid in env.bess:
        actions[aid] = (float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.005, 0.005)))

    obs, reward, costs, done, info = env.step(actions)
    total_reward += reward
    max_voltage = max(max_voltage, info["voltage"].max())
    min_voltage = min(min_voltage, info["voltage"].min())
    max_abs_soc_violation = max(max_abs_soc_violation, costs["c_soc"])
    n_steps += 1

check(f"episode runs to completion ({n_steps} steps)", n_steps == env.episode_len)
check("BESS local safe-action layer keeps c_soc at 0 pointwise, every step",
      max_abs_soc_violation == 0.0)
check("observations are finite (no NaN/inf from the power-flow solve)",
      all(np.all(np.isfinite(v)) for v in obs.values()))

print(f"    total reward over episode: {total_reward:.3f}")
print(f"    voltage range over episode: [{min_voltage:.4f}, {max_voltage:.4f}] pu"
      f"  (band: [{V_MIN}, {V_MAX}])")
print(f"    example agent observation shapes: "
      f"{ {aid: obs[aid].shape for aid in list(obs)[:4]} }")
print(f"    last-step reward breakdown (J_V,J_L,J_S,J_C,J_curt,J_soc): "
      f"{ {k: round(v,5) for k,v in info['breakdown'].items()} }")

print("\nAll checks passed.")
