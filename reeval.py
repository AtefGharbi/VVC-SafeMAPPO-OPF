"""Re-evaluate every saved policy on the held-out test scenarios with the
deterministic action rule fixed on the validation set (Beta mode), so that
all runs are evaluated identically regardless of when they were trained."""
import sys, os, glob, json
import numpy as np, torch
import mappo, profiles, run_train
from sens_table import SensTable

mappo.DET = "mode"
d = sys.argv[1] if len(sys.argv) > 1 else "runs/main"
feeder = sys.argv[2] if len(sys.argv) > 2 else "ieee34"
tabp = os.path.join(d, f"sens_table_{feeder}.pkl")
tab = SensTable.load(tabp) if os.path.exists(tabp) else None
scen = profiles.test_scenarios()
for p in sorted(glob.glob(os.path.join(d, f"{feeder}_*_s*.pt"))):
    j = p[:-3] + ".json"
    if not os.path.exists(j):
        continue
    r = json.load(open(j))
    if r.get("det_rule") == "mode":
        continue
    v = os.path.basename(p)[len(feeder) + 1:].rsplit("_s", 1)[0]
    cfg = mappo.Config(**{**r["cfg"], "budgets": tuple(r["cfg"]["budgets"])})
    env = mappo.make_env(cfg)
    pol = mappo.Policy(env, cfg)
    pol.load_state_dict(torch.load(p))
    r["eval_mean_rule"] = r["eval"]
    r["eval"], dt = mappo.evaluate(pol, scen)
    r["eval_ms_per_step"] = dt * 1e3
    if cfg.screen == "central" and tab is not None:
        r["eval_table"], _ = mappo.evaluate(pol, scen, screen="table", sens_table=tab)
        r["eval_noscreen"], _ = mappo.evaluate(pol, scen, screen="none")
    r["det_rule"] = "mode"
    json.dump(r, open(j, "w"))
    print("re-evaluated", os.path.basename(p), "VVR %.4f" % np.mean([e["vvr"] for e in r["eval"]]), flush=True)
