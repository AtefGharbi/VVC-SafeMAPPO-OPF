"""Section VI-I / Table 11: Safe MAPPO versus multi-period OPF on the IEEE 34
test days.  Same statistics as analysis.py: baselines are deterministic (mean
over the 40 scenarios); learned controllers are mean +/- 95% t-CI over seeds of
the per-seed mean over scenarios; comparisons with baselines use the paired
Wilcoxon test on per-scenario metrics averaged over seeds, with rank-biserial
effect size; learned-versus-learned comparisons use Welch's t-test on seed means."""
import json, glob, os
import numpy as np
from analysis import ci95, wilcoxon, welch, lost

D = "runs/v16"
T = 48
METR = ["vvr", "viol_steps", "maxdev", "loss_mwh", "lost", "curt_frac", "taps", "caps", "Jsum"]


def val(e, m):
    if m == "lost":
        return lost(e)
    if m == "viol_steps":
        return e["viol_steps"] / T
    return e[m]


def load_opf(mode):
    ev = []
    for a in range(0, 40, 10):
        f = f"{D}/ieee34_opf_{mode}_{a}_{a + 10}.json"
        ev += json.load(open(f))["eval"]
    assert len(ev) == 40
    return ev


def base_row(ev, ms):
    r = {m: np.array([val(e, m) for e in ev]) for m in METR}
    out = {m: dict(mean=float(r[m].max() if m == "maxdev" else r[m].mean())) for m in METR}
    out["per_scen"] = {m: r[m].tolist() for m in METR}
    out["ms"] = float(ms)
    return out


def learned_row(evs, ms):
    X = {m: np.array([[val(e, m) for e in ev] for ev in evs]) for m in METR}
    out = {}
    for m in METR:
        sm = X[m].max(1) if m == "maxdev" else X[m].mean(1)
        out[m] = dict(mean=float(sm.mean()), ci=ci95(sm), seeds=sm.tolist())
    out["per_scen"] = {m: X[m].mean(0).tolist() for m in METR}
    out["n"] = len(evs)
    out["ms"] = float(ms)
    return out


def main():
    R = {}
    base = json.load(open("runs/main/ieee34_baselines_test.json"))
    matched = json.load(open("runs/main/ieee34_matched_test.json"))
    R["Conventional VVC"] = base_row(base["Conventional VVC"]["eval"], base["Conventional VVC"]["ms_per_step"])
    R["Conventional VVC, matched information"] = base_row(matched["eval"], matched["ms_per_step"])
    R["CPIR"] = base_row(base["Centralised OPF (oracle)"]["eval"], base["Centralised OPF (oracle)"]["ms_per_step"])
    for mode, name in (("perfect", "OPF-perfect"), ("matched", "OPF-matched"), ("model_error", "OPF-model error")):
        ev = load_opf(mode)
        R[name] = base_row(ev, np.mean([e["ms_per_step"] for e in ev]))
    full = [json.load(open(f"runs/main/ieee34_full_s{s}.json")) for s in range(10)]
    R["Safe MAPPO, local-table screen"] = learned_row([r["eval_table"] for r in full],
                                                      np.mean([r["eval_ms_per_step"] for r in full]))
    R["Safe MAPPO, local-table screen (seeds 0-4)"] = learned_row([r["eval_table"] for r in full[:5]],
                                                                  np.mean([r["eval_ms_per_step"] for r in full[:5]]))
    pert = [json.load(open(f"{D}/ieee34_pert_full_s{s}.json")) for s in range(5)]
    R["Safe MAPPO, trained on perturbed model"] = learned_row([r["eval_plant_table"] for r in pert],
                                                              np.mean([r["eval_plant_ms_per_step"] for r in pert]))
    # ---------------- statistics
    S = {}
    sm = R["Safe MAPPO, local-table screen"]["per_scen"]
    for name in ("OPF-perfect", "OPF-matched", "OPF-model error", "Conventional VVC, matched information"):
        S[f"SafeMAPPO_vs_{name}"] = {m: wilcoxon(sm[m], R[name]["per_scen"][m]) for m in METR}
    om, oe = R["OPF-matched"]["per_scen"], R["OPF-model error"]["per_scen"]
    S["OPFmodelerror_vs_OPFmatched"] = {m: wilcoxon(oe[m], om[m]) for m in METR}
    S["OPFmatched_vs_ConvMatched"] = {m: wilcoxon(om[m], R["Conventional VVC, matched information"]["per_scen"][m]) for m in METR}
    a, b = R["Safe MAPPO, trained on perturbed model"], R["Safe MAPPO, local-table screen (seeds 0-4)"]
    S["SafeMAPPOpert_vs_SafeMAPPO_welch"] = {m: welch(a[m]["seeds"], b[m]["seeds"]) for m in METR}
    S["SafeMAPPOpert_vs_SafeMAPPO_paired"] = {m: wilcoxon(a["per_scen"][m], b["per_scen"][m]) for m in METR}
    # degradation under model error (absolute and relative)
    deg = {}
    for m in ("vvr", "viol_steps", "loss_mwh", "lost", "taps"):
        o = R["OPF-model error"][m]["mean"] - R["OPF-matched"][m]["mean"]
        l = a[m]["mean"] - b[m]["mean"]
        deg[m] = dict(opf=o, safe_mappo=l)
    R["_stats"] = S
    R["_degradation"] = deg
    json.dump(R, open(f"{D}/results_v16.json", "w"), indent=1)
    # ---------------- print
    hdr = f"{'Controller':48s} {'VVR%':>14s} {'viol.int%':>10s} {'worst':>7s} {'loss':>13s} {'lost':>13s} {'curt%':>6s} {'taps':>12s} {'ms':>7s}"
    print(hdr)
    for k, r in R.items():
        if k.startswith("_"):
            continue
        f = lambda m, s=100 if m in ("vvr", "viol_steps", "curt_frac") else 1, p=2: (
            f"{r[m]['mean']*s:.{p}f}" + (f" ± {r[m]['ci']*s:.{p}f}" if "ci" in r[m] else ""))
        print(f"{k:48s} {f('vvr'):>14s} {f('viol_steps', p=1):>10s} {r['maxdev']['mean']:7.3f} {f('loss_mwh'):>13s} "
              f"{f('lost'):>13s} {r['curt_frac']['mean']*100:6.1f} {f('taps', p=1):>12s} {r['ms']:7.1f}")
    for k, v in S.items():
        print(k, {m: (round(x.get("p", np.nan), 4), round(x.get("rbc", x.get("d", np.nan)), 2)) for m, x in v.items()
                  if m in ("vvr", "viol_steps", "loss_mwh", "lost", "taps")})
    print("degradation", json.dumps(deg, indent=0))


if __name__ == "__main__":
    main()
