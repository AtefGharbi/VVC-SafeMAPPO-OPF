"""Matched-information conventional VVC on the IEEE 34 test days."""
import json, os, time, sys
import numpy as np
import vvcenv, baselines as B, profiles, mappo
fd = sys.argv[1] if len(sys.argv) > 1 else "ieee34"
out = sys.argv[2] if len(sys.argv) > 2 else "runs/main"
env = vvcenv.VVCEnv(fd, projection=True, screen="none")
env.spec = {**env.spec, "n_tap_max": 10 ** 6}          # same tap freedom as native RegControl
ctrl = B.ConventionalDelayed()
ev, Vs = [], []; t0 = time.time()
for ld, pd in profiles.test_scenarios():
    o, V = B.run_episode(env, ctrl, ld, pd, record=True)
    ev.append(mappo.summarize(o)); Vs.append(V)
dt = (time.time() - t0) / (40 * 48)
np.save(os.path.join(out, f"{fd}_test_V_Matched.npy"), np.array(Vs, dtype=np.float32))
json.dump(dict(eval=ev, ms_per_step=dt * 1e3), open(os.path.join(out, f"{fd}_matched_test.json"), "w"))
print(fd, "matched conventional VVR %.4f loss %.3f taps %.1f" % (np.mean([e["vvr"] for e in ev]), np.mean([e["loss_mwh"] for e in ev]), np.mean([e["taps"] for e in ev])))
