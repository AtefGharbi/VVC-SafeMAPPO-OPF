"""Section VI-J (V17): OPF without load metering and with an unreliable link.
Statistics as in analysis.py / analysis_v16.py."""
import json
import numpy as np
from analysis import ci95, wilcoxon
from analysis_v16 import val, load_opf, base_row, learned_row, METR
from vvcenv import V_MIN, V_MAX, VTOL, T
import profiles


def load(mode, plant, d):
    ev = []
    for a in range(0, 40, 10):
        ev += json.load(open(f"{d}/{plant}_opf_{mode}_{a}_{a + 10}.json"))["eval"]
    assert len(ev) == 40
    return ev


def V(mode, plant, d):
    return np.concatenate([np.load(f"{d}/{plant}_opf_{mode}_{a}_{a + 10}_V.npy") for a in range(0, 40, 10)])


def outage_windows():
    W = []
    for ld, pd in profiles.test_scenarios():
        rng = np.random.default_rng(1000 * ld + 17)
        st = int(rng.integers(16, 36)); W.append((st, st + 8))
    return W


def main():
    R = {}
    hb = json.load(open("runs/v17/ieee34_hetload_baselines.json"))
    R["het: Conventional VVC"] = base_row(hb["Conventional VVC"], 0)
    R["het: Conventional VVC, matched information"] = base_row(hb["Conventional VVC, matched information"], 0)
    for mode, name in (("matched", "het: OPF, full load metering"), ("limited_obs", "het: OPF, substation + device measurements")):
        ev = load(mode, "ieee34_hetload", "runs/v17")
        R[name] = base_row(ev, np.mean([e["ms_per_step"] for e in ev]))
    R["het: Safe MAPPO, local-table screen"] = learned_row(hb["Safe MAPPO, local-table screen"], 3.0)
    # nominal plant, unreliable link
    base = json.load(open("runs/main/ieee34_matched_test.json"))
    R["nom: Conventional VVC, matched information"] = base_row(base["eval"], base["ms_per_step"])
    ev = load_opf("matched"); R["nom: OPF-matched, reliable link"] = base_row(ev, np.mean([e["ms_per_step"] for e in ev]))
    for mode, name in (("comm_iid", "nom: OPF-matched, 20% link loss"), ("comm_outage", "nom: OPF-matched, 4-h outage per day")):
        ev = load(mode, "ieee34", "runs/v17")
        R[name] = base_row(ev, np.mean([e["ms_per_step"] for e in ev]))
    full = [json.load(open(f"runs/main/ieee34_full_s{s}.json")) for s in range(10)]
    R["nom: Safe MAPPO, local-table screen"] = learned_row([r["eval_table"] for r in full],
                                                           np.mean([r["eval_ms_per_step"] for r in full]))
    S = {}
    P = lambda k: R[k]["per_scen"]
    pairs = [("het: OPF, substation + device measurements", "het: OPF, full load metering"),
             ("het: Safe MAPPO, local-table screen", "het: OPF, substation + device measurements"),
             ("het: Safe MAPPO, local-table screen", "het: Conventional VVC, matched information"),
             ("het: OPF, substation + device measurements", "het: Conventional VVC, matched information"),
             ("nom: OPF-matched, 20% link loss", "nom: OPF-matched, reliable link"),
             ("nom: OPF-matched, 4-h outage per day", "nom: OPF-matched, reliable link"),
             ("nom: Safe MAPPO, local-table screen", "nom: OPF-matched, 20% link loss"),
             ("nom: Safe MAPPO, local-table screen", "nom: OPF-matched, 4-h outage per day"),
             ("nom: OPF-matched, 4-h outage per day", "nom: Conventional VVC, matched information"),
             ("nom: OPF-matched, 20% link loss", "nom: Conventional VVC, matched information")]
    for a, b in pairs:
        S[f"{a} VS {b}"] = {m: wilcoxon(P(a)[m], P(b)[m]) for m in METR}
    # violations inside the outage windows (OPF with outage vs reliable OPF, same intervals)
    Vo, Vm = V("comm_outage", "ieee34", "runs/v17"), np.concatenate(
        [np.load(f"runs/v16/ieee34_opf_matched_{a}_{a + 10}_V.npy") for a in range(0, 40, 10)])
    bad = lambda X: ((X > V_MAX + VTOL) | (X < V_MIN - VTOL)).mean(-1)      # (days, T)
    bo, bm = bad(Vo), bad(Vm)
    W = outage_windows()
    # V[k] is the voltage after the step that applied set points chosen at t=k; outage covers k in [st, st+8)
    win_o = [bo[i, s:e].mean() for i, (s, e) in enumerate(W)]
    win_m = [bm[i, s:e].mean() for i, (s, e) in enumerate(W)]
    out_o = [np.delete(bo[i], range(s, e)).mean() for i, (s, e) in enumerate(W)]
    out_m = [np.delete(bm[i], range(s, e)).mean() for i, (s, e) in enumerate(W)]
    R["_outage_window"] = dict(vvr_in_window_outage=float(np.mean(win_o)), vvr_in_window_reliable=float(np.mean(win_m)),
                               vvr_outside_outage=float(np.mean(out_o)), vvr_outside_reliable=float(np.mean(out_m)),
                               test_in_window=wilcoxon(win_o, win_m))
    R["_stats"] = S
    json.dump(R, open("runs/v17/results_v17.json", "w"), indent=1)
    for k, r in R.items():
        if k.startswith("_"):
            continue
        def f(m, s=1, p=2):
            x = r[m]; t = f"{x['mean']*s:.{p}f}"
            return t + (f"±{x['ci']*s:.{p}f}" if "ci" in x else "")
        print(f"{k[:52]:52s} VVR {f('vvr',100,3):>12s} vint {f('viol_steps',100,1):>9s} worst {r['maxdev']['mean']:.3f} "
              f"loss {f('loss_mwh'):>10s} taps {f('taps',1,1):>10s} curt {r['curt_frac']['mean']*100:.1f} J {r['Jsum']['mean']:.3f} ms {r['ms']:.0f}")
    for k, v in S.items():
        print(k, {m: (round(x["p"], 4), round(x.get("rbc", 0), 2), round(x.get("mean_diff", x.get("diff", 0)), 4))
                  for m, x in v.items() if m in ("vvr", "viol_steps", "loss_mwh", "taps")})
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)})
                      for k, v in R["_outage_window"].items()}, indent=0))


if __name__ == "__main__":
    main()
