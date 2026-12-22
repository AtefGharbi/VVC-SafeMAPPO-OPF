"""Section VI-I: evaluate Safe MAPPO trained on the perturbed model (ieee34_pert)
on the unchanged plant (official IEEE 34 feeder), deployed as in Table 6: the
voltage screen uses the offline local sensitivity table, which is itself
built on the perturbed model (runs/sens_table_ieee34_pert.pkl).
The deterministic action rule is the one of reeval.py (Beta mode)."""
import json, os
import numpy as np, torch
import mappo, profiles
from sens_table import SensTable

mappo.DET = "mode"
tab = SensTable.load("runs/sens_table_ieee34_pert.pkl")
scen = profiles.test_scenarios()
for s in range(5):
    base = f"runs/v16/ieee34_pert_full_s{s}"
    r = json.load(open(base + ".json"))
    cfg = mappo.Config(**{**r["cfg"], "budgets": tuple(r["cfg"]["budgets"])})
    pol = mappo.Policy(mappo.make_env(cfg), cfg)
    pol.load_state_dict(torch.load(base + ".pt"))
    r["eval_model"], _ = mappo.evaluate(pol, scen, screen="table", sens_table=tab)   # on its own (wrong) model
    pol.cfg.feeder = "ieee34"                                                       # deploy on the true plant
    r["eval_plant_table"], dt = mappo.evaluate(pol, scen, screen="table", sens_table=tab)
    r["eval_plant_ms_per_step"] = dt * 1e3
    r["det_rule"] = "mode"
    json.dump(r, open(base + ".json", "w"))
    e = r["eval_plant_table"]
    print(f"seed {s}: plant VVR {np.mean([x['vvr'] for x in e]):.4f} loss {np.mean([x['loss_mwh'] for x in e]):.3f} "
          f"taps {np.mean([x['taps'] for x in e]):.1f} | own-model VVR {np.mean([x['vvr'] for x in r['eval_model']]):.4f}",
          flush=True)
