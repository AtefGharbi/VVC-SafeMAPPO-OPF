"""CLI: train one configuration/seed, evaluate on held-out scenarios, save JSON + weights."""
import argparse, json, os, time, pickle
import numpy as np, torch
import mappo, profiles
from sens_table import SensTable

VARIANTS = {
    "full":      dict(lag=True,  proj=True,  screen="central", fbc=False),
    "mappo":     dict(lag=False, proj=False, screen="none",    fbc=False),
    "proj":      dict(lag=False, proj=True,  screen="none",    fbc=False),
    "lag":       dict(lag=True,  proj=False, screen="none",    fbc=False),
    "screen":    dict(lag=False, proj=False, screen="central", fbc=False),
    "proj_lag":  dict(lag=True,  proj=True,  screen="none",    fbc=False),
    "fbc":       dict(lag=True,  proj=True,  screen="central", fbc=True),
    "gc1":       dict(lag=True,  proj=True,  screen="central", fbc=False, gamma_c=1.0),
    "ppo":       dict(lag=True,  proj=True,  screen="central", fbc=False, central=True),
    "full_pid":  dict(lag=True,  proj=True,  screen="central", fbc=False, dual="pid"),
    "full_max":  dict(lag=True,  proj=True,  screen="central", fbc=False, cost_mode="max"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feeder", default="ieee34"); ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default="runs/main"); ap.add_argument("--table", default=None)
    ap.add_argument("--eta", type=float, default=None); ap.add_argument("--val", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kw = dict(VARIANTS[a.variant])
    if a.eta is not None:
        kw["eta_lambda"] = a.eta
    cfg = mappo.Config(feeder=a.feeder, seed=a.seed, iters=a.iters, tag=a.variant, **kw)
    pol, hist = mappo.train(cfg, log_every=25)
    tag = f"{a.feeder}_{a.variant}_s{a.seed}" + (f"_eta{a.eta}" if a.eta is not None else "")
    torch.save(pol.state_dict(), os.path.join(a.out, tag + ".pt"))
    scen = profiles.val_scenarios() if a.val else profiles.test_scenarios()
    ev, dt = mappo.evaluate(pol, scen)
    res = dict(cfg=cfg.__dict__, hist=hist, eval=ev, eval_ms_per_step=dt * 1e3, n_params=pol.n_params,
               scenarios=scen)
    res["eval_val"], _ = mappo.evaluate(pol, profiles.val_scenarios())
    if a.table and cfg.screen == "central":
        tab = SensTable.load(a.table)
        ev2, _ = mappo.evaluate(pol, scen, screen="table", sens_table=tab)
        res["eval_table"] = ev2
        ev3, _ = mappo.evaluate(pol, scen, screen="none")
        res["eval_noscreen"] = ev3
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(res, f)
    print("DONE", tag, "eval VVR %.4f loss %.3f taps %.1f" % (np.mean([e["vvr"] for e in ev]),
          np.mean([e["loss_mwh"] for e in ev]), np.mean([e["taps"] for e in ev])))
