"""Evaluate the multi-period OPF benchmarks (Section VI-I) on the held-out days.

usage: python run_opf.py MODE [OUTDIR] [FIRST LAST]
MODE in {perfect, matched, model_error}; FIRST/LAST select a slice of the 40
test scenarios (for running slices in parallel); results are merged by
analysis_v16.py.
"""
import sys, os, json, time
import numpy as np
import vvcenv, profiles, mappo
from opf import MultiPeriodOPF

mode = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "runs/v16"
scen = profiles.test_scenarios()
a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, len(scen))
os.makedirs(out, exist_ok=True)
plant = os.environ.get("PLANT", "ieee34")
env = vvcenv.VVCEnv(plant, projection=True, screen="none")   # plant: official feeder unless PLANT is set
ctrl = MultiPeriodOPF(mode)
ev, Vs = [], []
for si in range(a, b):
    ld, pd = scen[si]
    env.set_native(False)
    env.reset(ld, pd); env._day = ld; env._pvday = pd
    infos, Vtr = [], []
    t0 = time.time(); n0 = len(ctrl.solve_times)
    for t in range(vvcenv.T):
        r, c, done, info = env.step(ctrl.act(env))
        info["r"] = r; info["c"] = c
        infos.append(info); Vtr.append(env.V.copy())
    s = mappo.summarize(infos, env.stats)
    s["ms_per_step"] = 1e3 * float(np.mean(ctrl.solve_times[n0:]))
    s["scenario"] = [ld, pd]
    ev.append(s); Vs.append(np.array(Vtr))
    print(f"{mode} scen {si:2d} day {ld:3d}/{pd:3d}: VVR {s['vvr']:.4f} loss {s['loss_mwh']:.3f} "
          f"taps {s['taps']} caps {s['caps']} curt {s['curt_frac']:.3f}  {s['ms_per_step']:.0f} ms/step "
          f"({time.time()-t0:.0f} s)", flush=True)
tag = f"{plant}_opf_{mode}_{a}_{b}"
np.save(os.path.join(out, tag + "_V.npy"), np.array(Vs, dtype=np.float32))
json.dump(dict(eval=ev, n_fallback=ctrl.n_fallback, n_link_down=ctrl.n_link_down), open(os.path.join(out, tag + ".json"), "w"))
print("DONE", tag, "fallbacks", ctrl.n_fallback)
