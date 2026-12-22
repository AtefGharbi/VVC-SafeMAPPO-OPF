"""V17, Section VI-J: conventional VVC (field and matched information) and Safe MAPPO
(10 seeds, local-table screen built on the nominal feeder, Beta-mode actions) on the
uneven-load plant ieee34_hetload."""
import json, numpy as np, torch
import vvcenv, baselines as B, profiles, mappo
from sens_table import SensTable
fd = "ieee34_hetload"; out = "runs/v17"; scen = profiles.test_scenarios()
R = {}
env = vvcenv.VVCEnv(fd, projection=True, screen="none")
R["Conventional VVC"] = [mappo.summarize(B.run_episode(env, B.Conventional(), ld, pd)[0]) for ld, pd in scen]
env = vvcenv.VVCEnv(fd, projection=True, screen="none"); env.spec = {**env.spec, "n_tap_max": 10 ** 6}
R["Conventional VVC, matched information"] = [mappo.summarize(B.run_episode(env, B.ConventionalDelayed(), ld, pd)[0]) for ld, pd in scen]
for k, v in R.items():
    print(k, "VVR %.4f loss %.3f taps %.1f" % tuple(np.mean([e[m] for e in v]) for m in ("vvr", "loss_mwh", "taps")), flush=True)
mappo.DET = "mode"
tab = SensTable.load("runs/sens_table_ieee34.pkl")
SM = []
for s in range(10):
    r = json.load(open(f"runs/main/ieee34_full_s{s}.json"))
    cfg = mappo.Config(**{**r["cfg"], "budgets": tuple(r["cfg"]["budgets"])})
    pol = mappo.Policy(mappo.make_env(cfg), cfg); pol.load_state_dict(torch.load(f"runs/main/ieee34_full_s{s}.pt"))
    pol.cfg.feeder = fd
    ev, dt = mappo.evaluate(pol, scen, screen="table", sens_table=tab)
    SM.append(ev)
    print("Safe MAPPO seed", s, "VVR %.4f loss %.3f" % (np.mean([e["vvr"] for e in ev]), np.mean([e["loss_mwh"] for e in ev])), flush=True)
R["Safe MAPPO, local-table screen"] = SM
json.dump(R, open(f"{out}/ieee34_hetload_baselines.json", "w"))
print("DONE")
