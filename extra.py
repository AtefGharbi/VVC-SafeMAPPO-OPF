"""extra.py -- IEEE 123 scalability, long-run convergence, and the exploratory
worst-node voltage cost (validation + test).  Writes runs/ieee123.json,
runs/long.json, runs/fullmax.json."""
import json, os, glob
import numpy as np, torch
import mappo, profiles, run_train
from analysis import load_runs, per_seed, summarize_learned, summarize_baseline, ci95, welch, RUNS

mappo.DET = "mode"


def eval_val(variant, seed, d=os.path.join(RUNS, "main")):
    r = json.load(open(os.path.join(d, f"ieee34_{variant}_s{seed}.json")))
    cfg = mappo.Config(**{**r["cfg"], "budgets": tuple(r["cfg"]["budgets"])})
    env = mappo.make_env(cfg); pol = mappo.Policy(env, cfg)
    pol.load_state_dict(torch.load(os.path.join(d, f"ieee34_{variant}_s{seed}.pt")))
    ev, _ = mappo.evaluate(pol, profiles.val_scenarios())
    return ev


def agg(evs):
    return {k: float(np.mean([np.mean([e[k] for e in ev]) for ev in evs])) for k in ("vvr", "loss_mwh", "taps", "curt_frac", "maxdev")} | \
           {"lost": float(np.mean([np.mean([e["loss_mwh"] + e["curt_mwh"] for e in ev]) for ev in evs])),
            "vvr_seeds": [float(np.mean([e["vvr"] for e in ev])) for ev in evs]}


def main():
    # ---------------- IEEE 123
    d = os.path.join(RUNS, "ieee123")
    if os.path.exists(os.path.join(d, "ieee123_baselines_test.json")):
        runs = load_runs(d, "ieee123")
        base = json.load(open(os.path.join(d, "ieee123_baselines_test.json")))
        mp = os.path.join(d, "ieee123_matched_test.json")
        if os.path.exists(mp):
            base["Conventional VVC (matched information)"] = json.load(open(mp))
        out = {"baselines": {k: summarize_baseline(v["eval"]) | {"ms_per_step": v["ms_per_step"]} for k, v in base.items() if k != "node_names"},
               "learned": {}}
        out["n_nodes"] = len(base["node_names"])
        for v, rl in runs.items():
            s = summarize_learned(per_seed(rl))
            s["ms_per_step"] = float(np.mean([r["eval_ms_per_step"] for r in rl]))
            s["n_params"] = rl[0]["n_params"]
            s["train_time_s"] = float(np.mean([r["hist"][-1]["time"] for r in rl]))
            s["s_per_iter"] = s["train_time_s"] / len(rl[0]["hist"])
            out["learned"][v] = s
        m34 = load_runs(os.path.join(RUNS, "main"))["full"]
        out["ieee34_s_per_iter"] = float(np.mean([r["hist"][-1]["time"] / len(r["hist"]) for r in m34]))
        json.dump(out, open(os.path.join(RUNS, "ieee123.json"), "w"), indent=1)
        print("ieee123", {v: (s["n_seeds"], round(s["vvr"]["mean"] * 100, 3), round(s["loss_mwh"]["mean"], 3)) for v, s in out["learned"].items()})
    # ---------------- long run
    fl = glob.glob(os.path.join(RUNS, "long", "ieee34_full_s100.json"))
    if fl:
        r = json.load(open(fl[0]))
        H = {k: np.array([h[k] for h in r["hist"]]) for k in ("ret", "vvr", "cV", "lamV", "proj_rate")}
        win = {}
        for a in (1000, 2000, 3000):
            win[str(a)] = {k: float(X[a - 100:a].mean()) for k, X in H.items()}
        ev = r["eval"]
        out = dict(windows=win, eval_vvr=float(np.mean([e["vvr"] for e in ev])),
                   eval_lost=float(np.mean([e["loss_mwh"] + e["curt_mwh"] for e in ev])),
                   eval_taps=float(np.mean([e["taps"] for e in ev])), det_rule=r.get("det_rule", "?"),
                   hist={k: X.tolist() for k, X in H.items()})
        json.dump(out, open(os.path.join(RUNS, "long.json"), "w"))
        print("long", win, out["eval_vvr"])
    # ---------------- worst-node cost (exploratory)
    seeds = sorted(int(p.split("_s")[-1][:-3]) for p in glob.glob(os.path.join(RUNS, "main", "ieee34_full_max_s*.pt")))
    if seeds:
        val_full = [eval_val("full", s) for s in seeds]
        val_max = [eval_val("full_max", s) for s in seeds]
        main_runs = load_runs(os.path.join(RUNS, "main"))
        tf = summarize_learned(per_seed([r for r in main_runs["full"] if r["cfg"]["seed"] in seeds]))
        tm = summarize_learned(per_seed(main_runs["full_max"]))
        out = dict(seeds=seeds, val_full=agg(val_full), val_max=agg(val_max), test_full_same_seeds=tf, test_max=tm,
                   welch_test_vvr=welch(tm["vvr"]["seeds"], tf["vvr"]["seeds"]),
                   welch_val_vvr=welch(agg(val_max)["vvr_seeds"], agg(val_full)["vvr_seeds"]))
        json.dump(out, open(os.path.join(RUNS, "fullmax.json"), "w"), indent=1)
        print("fullmax val", out["val_full"]["vvr"], out["val_max"]["vvr"], "test", tf["vvr"]["mean"], tm["vvr"]["mean"])


if __name__ == "__main__":
    main()
