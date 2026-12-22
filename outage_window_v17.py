"""V17: violation rate inside / outside the daily 4-h outage windows, for the
controllers that need no link (Safe MAPPO, 10 seeds; matched conventional VVC)."""
import json, numpy as np, torch
import mappo, profiles
from sens_table import SensTable
from analysis_v17 import outage_windows
from analysis import wilcoxon
from vvcenv import V_MIN, V_MAX, VTOL
mappo.DET = "mode"
W = outage_windows(); scen = profiles.test_scenarios()
tab = SensTable.load("runs/sens_table_ieee34.pkl")
win, out = [], []
for s in range(10):
    r = json.load(open(f"runs/main/ieee34_full_s{s}.json"))
    cfg = mappo.Config(**{**r["cfg"], "budgets": tuple(r["cfg"]["budgets"])})
    pol = mappo.Policy(mappo.make_env(cfg), cfg); pol.load_state_dict(torch.load(f"runs/main/ieee34_full_s{s}.pt"))
    env = mappo.make_env(cfg, sens_table=tab, screen="table"); pol.env = env; pol.ob = mappo.ObsBuilder(env)
    w_, o_ = [], []
    for (ld, pd), (a, b) in zip(scen, W):
        info = mappo.rollout_episode(env, pol, ld, pd, deterministic=True)["info"]
        v = np.array([i["vvr"] for i in info]); w_.append(v[a:b].mean()); o_.append(np.delete(v, range(a, b)).mean())
    win.append(w_); out.append(o_)
    print("seed", s, "in-window VVR %.4f" % np.mean(w_), flush=True)
win, out = np.array(win), np.array(out)
Vm = np.load("runs/v17/ieee34_test_V_Matched.npy")
bad = ((Vm > V_MAX + VTOL) | (Vm < V_MIN - VTOL)).mean(-1)
cw = [bad[i, a:b].mean() for i, (a, b) in enumerate(W)]
R = json.load(open("runs/v17/results_v17.json"))
ow = R["_outage_window"]
Vo = np.concatenate([np.load(f"runs/v17/ieee34_opf_comm_outage_{a}_{a + 10}_V.npy") for a in range(0, 40, 10)])
bo = ((Vo > V_MAX + VTOL) | (Vo < V_MIN - VTOL)).mean(-1); opf_w = [bo[i, a:b].mean() for i, (a, b) in enumerate(W)]
sm_seed = win.mean(1)
R["_outage_window"].update(safe_mappo_in_window=float(sm_seed.mean()), safe_mappo_in_window_ci=float(1.96 * sm_seed.std(ddof=1) / np.sqrt(10)) if False else None,
                           safe_mappo_in_window_seeds=sm_seed.tolist(), safe_mappo_outside=float(out.mean()),
                           conv_matched_in_window=float(np.mean(cw)),
                           test_safe_mappo_vs_opf_outage_in_window=wilcoxon(win.mean(0), opf_w),
                           test_conv_matched_vs_opf_outage_in_window=wilcoxon(cw, opf_w))
from analysis import ci95
R["_outage_window"]["safe_mappo_in_window_ci"] = ci95(sm_seed)
json.dump(R, open("runs/v17/results_v17.json", "w"), indent=1)
o = R["_outage_window"]
print("in window: OPF outage %.4f | OPF reliable %.4f | Safe MAPPO %.4f ± %.4f | Conv matched %.4f" % (
    o["vvr_in_window_outage"], o["vvr_in_window_reliable"], o["safe_mappo_in_window"], o["safe_mappo_in_window_ci"], o["conv_matched_in_window"]))
print("tests", {k: (round(v["p"], 4), round(v["rbc"], 2)) for k, v in o.items() if k.startswith("test")})

# extra tests (appended): Safe MAPPO vs matched conventional inside the windows;
# Safe MAPPO vs field conventional on the uneven-load feeder
R = json.load(open("runs/v17/results_v17.json"))
R["_outage_window"]["test_safe_mappo_vs_conv_matched_in_window"] = wilcoxon(win.mean(0), cw)
R["_stats"]["het: Safe MAPPO, local-table screen VS het: Conventional VVC"] = {
    m: wilcoxon(R["het: Safe MAPPO, local-table screen"]["per_scen"][m], R["het: Conventional VVC"]["per_scen"][m])
    for m in ("vvr", "viol_steps", "loss_mwh", "taps")}
json.dump(R, open("runs/v17/results_v17.json", "w"), indent=1)
print("SM vs conv matched in window", R["_outage_window"]["test_safe_mappo_vs_conv_matched_in_window"])
print("het SM vs field conv", {m: (round(v["p"], 4), round(v["rbc"], 2), round(v["mean_diff"], 4)) for m, v in R["_stats"]["het: Safe MAPPO, local-table screen VS het: Conventional VVC"].items()})
