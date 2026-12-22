"""
analysis.py -- aggregate all runs into results.json (single source of every
number quoted in the manuscript) and draw the figures.
"""
import json, glob, os, sys
import numpy as np
from scipy import stats

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "runs"))
FIG = os.path.join(RUNS, "figs")
os.makedirs(FIG, exist_ok=True)

METRICS = ["vvr", "maxdev", "vmin", "vmax", "loss_mwh", "curt_frac", "curt_mwh", "taps", "caps",
           "soc_viol", "inv_viol", "viol_steps", "Jsum", "proj_rate", "screen_rate", "cV"]
NAMES = {"full": "Safe MAPPO (full)", "mappo": "MAPPO (unconstrained)", "ppo": "Single-agent PPO (safe)",
         "proj": "MAPPO + projection", "lag": "MAPPO + Lagrangian", "screen": "MAPPO + screen",
         "proj_lag": "MAPPO + proj. + Lagr.", "fbc": "Safe MAPPO, feasible-by-constr.",
         "gc1": "Safe MAPPO, gamma_c = 1"}


def lost(e):
    return e["loss_mwh"] + e["curt_mwh"]


def load_runs(d, feeder="ieee34"):
    runs = {}
    for f in sorted(glob.glob(os.path.join(d, f"{feeder}_*_s*.json"))):
        b = os.path.basename(f)[:-5]
        if "_eta" in b:
            continue
        v = b[len(feeder) + 1:].rsplit("_s", 1)[0]
        runs.setdefault(v, []).append(json.load(open(f)))
    return runs


def per_seed(runlist, key="eval"):
    """(n_seed, n_scen) arrays per metric."""
    out = {}
    for m in METRICS + ["lost"]:
        rows = []
        for r in runlist:
            ev = r[key]
            rows.append([lost(e) if m == "lost" else e.get(m, np.nan) for e in ev])
        out[m] = np.array(rows, float)
    return out


def ci95(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n))


def summarize_learned(A):
    s = {}
    for m, X in A.items():
        sm = np.nanmean(X, 1)            # per-seed mean over scenarios
        if m in ("maxdev", "vmax"):
            sm = np.nanmax(X, 1)
        if m == "vmin":
            sm = np.nanmin(X, 1)
        s[m] = dict(mean=float(np.mean(sm)), std=float(np.std(sm, ddof=1)) if len(sm) > 1 else 0.0,
                    ci=ci95(sm), seeds=sm.tolist())
    s["n_seeds"] = int(next(iter(A.values())).shape[0])
    return s


def summarize_baseline(ev):
    s = {}
    for m in METRICS + ["lost"]:
        x = np.array([lost(e) if m == "lost" else e.get(m, np.nan) for e in ev], float)
        agg = np.nanmax(x) if m in ("maxdev", "vmax") else np.nanmin(x) if m == "vmin" else np.nanmean(x)
        s[m] = dict(mean=float(agg), std=float(np.nanstd(x, ddof=1)), ci=ci95(x), per_scen=x.tolist())
    return s


def wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    nz = d[np.abs(d) > 1e-12]
    if len(nz) < 1:
        return dict(p=1.0, median_diff=0.0, rbc=0.0, n=len(d))
    res = stats.wilcoxon(a, b, zero_method="wilcox")
    r = stats.rankdata(np.abs(nz))
    rbc = (r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()
    return dict(p=float(res.pvalue), median_diff=float(np.median(d)), mean_diff=float(np.mean(d)), rbc=float(rbc), n=int(len(d)))


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b)
    t = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return dict(p=float(t.pvalue), diff=float(a.mean() - b.mean()), d=float((a.mean() - b.mean()) / sp) if sp > 0 else 0.0)


def main():
    R = {}
    d = os.path.join(RUNS, "main")
    runs = load_runs(d)
    base = json.load(open(os.path.join(d, "ieee34_baselines_test.json")))
    mp = os.path.join(d, "ieee34_matched_test.json")
    if os.path.exists(mp):
        base["Conventional VVC (matched information)"] = json.load(open(mp))
    R["baselines"] = {k: summarize_baseline(v["eval"]) for k, v in base.items() if k != "node_names"}
    for k, v in base.items():
        if k != "node_names":
            R["baselines"][k]["ms_per_step"] = v["ms_per_step"]
    R["learned"] = {}
    A_all = {}
    for v, rl in runs.items():
        A = per_seed(rl)
        A_all[v] = A
        s = summarize_learned(A)
        s["ms_per_step"] = float(np.mean([r["eval_ms_per_step"] for r in rl]))
        s["n_params"] = rl[0]["n_params"]
        s["train_time_s"] = float(np.mean([r["hist"][-1]["time"] for r in rl]))
        if "eval_table" in rl[0]:
            s["table"] = summarize_learned(per_seed(rl, "eval_table"))
            s["noscreen"] = summarize_learned(per_seed(rl, "eval_noscreen"))
            A_all[v + "_table"] = per_seed(rl, "eval_table")
            A_all[v + "_noscreen"] = per_seed(rl, "eval_noscreen")
        R["learned"][v] = s
    # ---- statistics
    S = {}
    conv = R["baselines"]["Conventional VVC"]
    nocon = R["baselines"]["No control"]
    orc = R["baselines"]["Centralised OPF (oracle)"]
    for v, A in A_all.items():
        S[v] = {}
        for m in ["vvr", "loss_mwh", "lost", "taps", "curt_frac", "Jsum", "viol_steps"]:
            sc = np.nanmean(A[m], 0)     # seed-averaged per scenario
            S[v]["vs_conv_" + m] = wilcoxon(sc, conv[m]["per_scen"])
            S[v]["vs_nocontrol_" + m] = wilcoxon(sc, nocon[m]["per_scen"])
            S[v]["vs_oracle_" + m] = wilcoxon(sc, orc[m]["per_scen"])
            if "Conventional VVC (matched information)" in R["baselines"]:
                S[v]["vs_matched_" + m] = wilcoxon(sc, R["baselines"]["Conventional VVC (matched information)"][m]["per_scen"])
            if v != "full" and "full" in A_all:
                S[v]["vs_full_welch_" + m] = welch(np.nanmean(A_all["full"][m], 1), np.nanmean(A[m], 1))
                S[v]["vs_full_wilcoxon_" + m] = wilcoxon(np.nanmean(A_all["full"][m], 0), sc)
        # fraction of seeds beating conventional on mean VVR / loss
        S[v]["frac_seeds_vvr_below_conv"] = float(np.mean(np.nanmean(A["vvr"], 1) < conv["vvr"]["mean"]))
        S[v]["frac_seeds_loss_below_conv"] = float(np.mean(np.nanmean(A["loss_mwh"], 1) < conv["loss_mwh"]["mean"]))
    R["stats"] = S
    # ---- adverse-scenario subsets
    import profiles
    scen = profiles.test_scenarios()
    st = [profiles.day_stats(a, b) for a, b in scen]
    pk = np.argsort([-x["peak_load"] for x in st])[:8].tolist()
    pv = np.argsort([-x["pv_over_load_noon"] for x in st])[:8].tolist()
    meas = [len(scen) - 3, len(scen) - 2, len(scen) - 1]
    R["subsets"] = {}
    for nm, idx in (("peak_load", pk), ("high_pv", pv), ("measured_pv", meas)):
        sub = {}
        for k in ("No control", "Conventional VVC", "Centralised OPF (oracle)"):
            sub[k] = {m: float(np.mean(np.array(R["baselines"][k][m]["per_scen"])[idx])) for m in ("vvr", "loss_mwh", "lost", "taps")}
        for v in ("full", "mappo", "ppo"):
            if v in A_all:
                sub[v] = {m: float(np.mean(A_all[v][m][:, idx])) for m in ("vvr", "loss_mwh", "lost", "taps")}
                sub[v]["vvr_seed_ci"] = ci95(np.mean(A_all[v]["vvr"][:, idx], 1))
        R["subsets"][nm] = dict(idx=idx, days=[scen[i] for i in idx], res=sub)
    # ---- training curves
    R["curves"] = {}
    for v, rl in runs.items():
        H = {k: np.array([[h[k] for h in r["hist"]] for r in rl]) for k in ("ret", "vvr", "cV", "lamV", "proj_rate", "screen_rate", "loss", "taps")}
        n_it = H["ret"].shape[1]
        w = 50
        R["curves"][v] = {k: dict(final_mean=float(X[:, -w:].mean()), final_ci=ci95(X[:, -w:].mean(1)),
                                  first_mean=float(X[:, :w].mean()),
                                  mid_mean=float(X[:, n_it // 2 - w // 2: n_it // 2 + w // 2].mean()))
                          for k, X in H.items()}
        R["curves"][v]["n_iters"] = int(n_it)
    # ---- extras
    for name in ("crosscheck_nr.json", "diag_ieee34.json"):
        p = os.path.join(RUNS, name)
        if os.path.exists(p):
            R[name[:-5]] = json.load(open(p))
    p = os.path.join(RUNS, "sens_table_ieee34.pkl")
    if os.path.exists(p):
        import pickle
        R["sens_table"] = pickle.load(open(p, "rb"))["r2"]
    for extra in ("long", "ieee123", "screen_acc", "phase", "fullmax"):
        p = os.path.join(RUNS, f"{extra}.json")
        if os.path.exists(p):
            R[extra] = json.load(open(p))
    json.dump(R, open(os.path.join(RUNS, "results.json"), "w"), indent=1)
    return R, runs, A_all


if __name__ == "__main__":
    R, runs, A = main()
    print("learned:", {k: (v["n_seeds"], round(v["vvr"]["mean"] * 100, 3), round(v["loss_mwh"]["mean"], 3)) for k, v in R["learned"].items()})
    print("baselines:", {k: (round(v["vvr"]["mean"] * 100, 3), round(v["loss_mwh"]["mean"], 3)) for k, v in R["baselines"].items()})
