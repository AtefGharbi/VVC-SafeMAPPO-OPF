"""Evaluate non-learning baselines on held-out (or validation) scenarios."""
import sys, json, time, os
import numpy as np
import vvcenv, baselines as B, profiles, mappo

if __name__ == "__main__":
    fd = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "test"
    out = sys.argv[3] if len(sys.argv) > 3 else "runs/main"
    os.makedirs(out, exist_ok=True)
    scen = profiles.test_scenarios() if which == "test" else profiles.val_scenarios()
    env = vvcenv.VVCEnv(fd, projection=True, screen="none")
    res = {}
    for ctrl in [B.NoControl(), B.Conventional(), B.OracleOPF()]:
        t0 = time.time(); ev = []; Vs = []
        for ld, pd in scen:
            st0 = None
            o, V = B.run_episode(env, ctrl, ld, pd, record=True)
            ev.append(mappo.summarize(o)); Vs.append(V)
        dt = (time.time() - t0) / (len(scen) * vvcenv.T)
        res[ctrl.name] = dict(eval=ev, ms_per_step=dt * 1e3)
        np.save(os.path.join(out, f"{fd}_{which}_V_{ctrl.name.split()[0]}.npy"), np.array(Vs, dtype=np.float32))
        print(fd, ctrl.name, "VVR %.4f loss %.3f taps %.1f curt %.3f J %.3f  %.1f ms/step" % (
            np.mean([e["vvr"] for e in ev]), np.mean([e["loss_mwh"] for e in ev]), np.mean([e["taps"] for e in ev]),
            np.mean([e["curt_frac"] for e in ev]), np.mean([e["Jsum"] for e in ev]), dt * 1e3), flush=True)
    res["node_names"] = env.be.node_names
    json.dump(res, open(os.path.join(out, f"{fd}_baselines_{which}.json"), "w"))
