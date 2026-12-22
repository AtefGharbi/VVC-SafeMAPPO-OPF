"""Fill {{expression}} placeholders in the manuscript from runs/results.json.
Every number in the results text is computed here, never typed by hand."""
import json, re, sys, os, subprocess
import numpy as np

RUNS = os.environ.get("VVC_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
R = json.load(open(os.path.join(RUNS, "results.json")))
L, B, S = R["learned"], R["baselines"], R["stats"]
M = json.load(open(os.path.join(RUNS, "meta.json")))
CONV, NOC, ORC = B["Conventional VVC"], B["No control"], B["Centralised OPF (oracle)"]
CONVM = B.get("Conventional VVC (matched information)")


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def f(x, d=2):
    return f"{x:.{d}f}"


def pm(s, k, sc=1.0, d=2):
    return f"{s[k]['mean'] * sc:.{d}f} ± {s[k]['ci'] * sc:.{d}f}"


def p(x):
    return "< 0.001" if x < 0.001 else f"= {x:.3f}" if x < 0.1 else f"= {x:.2f}"


def rel(a, b):          # percent change of a relative to b
    return f"{100 * (a - b) / b:.0f}".replace("-", "\u2212")


def relabs(a, b):
    return f"{abs(100 * (a - b) / b):.0f}"


def med(s, k, sc=1.0, d=2):
    return f"{np.median(s[k]['seeds']) * sc:.{d}f}"


def fill(text):
    ns = dict(globals())

    def rep(m):
        expr = m.group(1)
        try:
            return str(eval(expr, ns))
        except Exception as e:
            print("FAILED:", expr, e, file=sys.stderr)
            return "{{" + expr + "}}"
    return re.sub(r"\{\{(.+?)\}\}", rep, text, flags=re.S)


# ------------------------------------------------------------------ tables
def _row_b(name, s, ms):
    return (f"| {name} | {pct(s['vvr']['mean'])} | {pct(s['viol_steps']['mean'] / 48, 1)} | {f(s['maxdev']['mean'], 3)} | "
            f"{f(s['loss_mwh']['mean'])} | {pct(s['curt_frac']['mean'], 1)} | {f(s['lost']['mean'])} | {f(s['taps']['mean'], 1)} | "
            f"{f(s['caps']['mean'], 1)} | {f(s['inv_viol']['mean'], 2)} / {f(s['soc_viol']['mean'], 3)} | {f(ms, 1)} |")


def _row_l(name, s, ms):
    return (f"| {name} | {pm(s, 'vvr', 100)} | {pct(s['viol_steps']['mean'] / 48, 1)} | {f(s['maxdev']['mean'], 3)} | "
            f"{pm(s, 'loss_mwh')} | {pct(s['curt_frac']['mean'], 1)} | {pm(s, 'lost')} | {pm(s, 'taps', 1, 1)} | "
            f"{f(s['caps']['mean'], 1)} | {f(s['inv_viol']['mean'], 2)} / {f(s['soc_viol']['mean'], 3)} | {f(ms, 1)} |")


def main_table():
    h = ["| Controller | VVR (%) | Intervals with violation (%) | Worst \\|ΔV\\| (p.u.) | Losses (MWh/d) | Curtail. (%) | Lost energy (MWh/d) | Taps /d | Cap ops /d | Inv. / SOC viol. | ms/step |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    h.append(_row_b("No control", NOC, NOC["ms_per_step"]))
    h.append(_row_b("Conventional VVC", CONV, CONV["ms_per_step"]))
    h.append(_row_b("Conventional VVC, matched information", CONVM, CONVM["ms_per_step"]))
    h.append(_row_b("CPIR (perfect information)", ORC, ORC["ms_per_step"]))
    h.append(_row_l(f"Single-agent PPO, safe (n={L['ppo']['n_seeds']})", L["ppo"], L["ppo"]["ms_per_step"]))
    h.append(_row_l(f"MAPPO, unconstrained (n={L['mappo']['n_seeds']})", L["mappo"], L["mappo"]["ms_per_step"]))
    h.append(_row_l(f"Safe MAPPO, central screen (n={L['full']['n_seeds']})", L["full"], L["full"]["ms_per_step"]))
    t = dict(L["full"]["table"]); 
    h.append(_row_l(f"Safe MAPPO, local-table screen (n={L['full']['n_seeds']})", t, L["full"]["ms_per_step"]))
    return "\n".join(h)


ABL = [("mappo", "–", "–", "–", "–"), ("proj", "✓", "–", "–", "–"), ("lag", "–", "✓", "–", "–"),
       ("screen", "–", "–", "✓", "–"), ("proj_lag", "✓", "✓", "–", "–"), ("full", "✓", "✓", "✓", "–"),
       ("fbc", "FBC", "✓", "✓", "–"), ("gc1", "✓", "✓", "✓", "γc = 1"), ("full_pid", "✓", "PID", "✓", "–"), ("ppo", "✓", "✓", "✓", "central actor")]


def ablation_table():
    h = ["| Variant | Proj. | Lagr. | Screen | Other | n | VVR (%) mean ± CI [median] | Lost energy (MWh/d) | Taps /d | Inv. viol. | SOC viol. | Proj. rate (%) | p (VVR vs full) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"mappo": "MAPPO", "proj": "+ projection", "lag": "+ Lagrangian", "screen": "+ screen", "proj_lag": "+ proj. + Lagr.",
             "full": "Safe MAPPO (full)", "fbc": "Full, FBC (11)", "gc1": "Full, γc = 1", "full_pid": "Full, PID dual update", "ppo": "Single-agent PPO"}
    for v, a, b, c, d in ABL:
        if v not in L:
            continue
        s = L[v]
        pv = "—" if v == "full" else p(S[v]["vs_full_welch_vvr"]["p"]).replace("= ", "").replace("< ", "<")
        h.append(f"| {names[v]} | {a} | {b} | {c} | {d} | {s['n_seeds']} | {pm(s, 'vvr', 100)} [{med(s, 'vvr', 100)}] | {pm(s, 'lost')} | "
                 f"{f(s['taps']['mean'], 1)} | {f(s['inv_viol']['mean'], 2)} | {f(s['soc_viol']['mean'], 3)} | {pct(s['proj_rate']['mean'], 1)} | {pv} |")
    return "\n".join(h)


def diag_table():
    rows = ["| Load level | Taps | Tap positions (1a,1b,1c / 2a,2b,2c) | Vmin (p.u.) | Vmax (p.u.) | Violating phase-nodes | Worst node |",
            "|---|---|---|---|---|---|---|"]
    for r in R["diag_ieee34"]:
        t = r["taps"]
        rows.append(f"| {r['load']:.1f} | {'neutral' if r['mode'] == 'neutral' else 'RegControl'} | "
                    f"{t[0]},{t[1]},{t[2]} / {t[3]},{t[4]},{t[5]} | {r['vmin']:.3f} | {r['vmax']:.3f} | {r['n_viol']}/{r['n_nodes']} | {r['worst']} |")
    return "\n".join(rows)


def phase_table():
    P = R["phase"]
    zs = ["upstream of Reg1", "between Reg1 and Reg2", "downstream of Reg2", "4.16-kV lateral (888-890)"]
    h = ["| Controller | VVR, per phase (%) | VVR, phase-averaged (%) | VVR on phase a / b / c (%) | Undervoltage share (%) | Zone share U / B / D / L (%) |",
         "|---|---|---|---|---|---|"]
    for k, nm in (("No control", "No control"), ("Conventional VVC", "Conventional VVC"), ("Centralised OPF (oracle)", "CPIR"),
                  ("mappo", "MAPPO (10 seeds)"), ("full", "Safe MAPPO (10 seeds)")):
        q = P[k]
        h.append(f"| {nm} | {pct(q['per_phase_vvr'])} | {pct(q['phase_avg_vvr'])} | {pct(q['vvr_phase_a'])} / {pct(q['vvr_phase_b'])} / {pct(q['vvr_phase_c'])} | "
                 f"{pct(q['under_share'], 0)} | {' / '.join(pct(q['zone_share'].get(z, 0), 0) for z in zs)} |")
    return "\n".join(h)


def subset_table():
    h = ["| Subset (scenarios) | No control | Conv. VVC | CPIR | MAPPO | Safe MAPPO |", "|---|---|---|---|---|---|"]
    for k, nm in (("peak_load", "8 highest-peak-load days"), ("high_pv", "8 highest midday PV/load days"), ("measured_pv", "3 measured-PV days")):
        r = R["subsets"][k]["res"]
        h.append(f"| {nm} | {pct(r['No control']['vvr'])} | {pct(r['Conventional VVC']['vvr'])} | {pct(r['Centralised OPF (oracle)']['vvr'])} | "
                 f"{pct(r['mappo']['vvr'])} | {pct(r['full']['vvr'])} ± {pct(r['full']['vvr_seed_ci'])} |")
    return "\n".join(h)


def ieee123_table():
    I = R["ieee123"]; Bb = I["baselines"]; Ll = I["learned"]
    h = ["| Controller | VVR (%) | Worst \\|ΔV\\| (p.u.) | Losses (MWh/d) | Curtail. (%) | Lost energy (MWh/d) | Taps /d | ms/step |", "|---|---|---|---|---|---|---|---|"]
    for k, nm in (("No control", "No control"), ("Conventional VVC", "Conventional VVC"), ("Conventional VVC (matched information)", "Conventional VVC, matched inform."), ("Centralised OPF (oracle)", "CPIR")):
        s = Bb[k]
        h.append(f"| {nm} | {pct(s['vvr']['mean'], 3)} | {f(s['maxdev']['mean'], 3)} | {f(s['loss_mwh']['mean'])} | {pct(s['curt_frac']['mean'], 1)} | {f(s['lost']['mean'])} | {f(s['taps']['mean'], 1)} | {f(s['ms_per_step'], 1)} |")
    for k, nm in (("mappo", "MAPPO (unconstrained)"), ("full", "Safe MAPPO, dual ascent (10)"), ("full_pid", "Safe MAPPO, PID dual update")):
        s = Ll[k]
        h.append(f"| {nm} | {pm(s, 'vvr', 100, 3)} | {f(s['maxdev']['mean'], 3)} | {pm(s, 'loss_mwh')} | {pct(s['curt_frac']['mean'], 1)} | {pm(s, 'lost')} | {pm(s, 'taps', 1, 1)} | {f(s['ms_per_step'], 1)} |")
    return "\n".join(h)


def i123(v):
    out = []
    for s in range(3):
        r = json.load(open(os.path.join(RUNS, "ieee123", f"ieee123_{v}_s{s}.json")))
        e = r["eval"]
        out.append(dict(lam=r["hist"][-1]["lamV"], curt=np.mean([x["curt_frac"] for x in e]),
                        lost=np.mean([x["loss_mwh"] + x["curt_mwh"] for x in e])))
    return out


def fullmax_sentence():
    F = R["fullmax"]
    better_val = F["val_max"]["vvr"] < F["val_full"]["vvr"] and F["welch_val_vvr"]["p"] < 0.05
    better_test = F["test_max"]["vvr"]["mean"] < F["test_full_same_seeds"]["vvr"]["mean"] and F["welch_test_vvr"]["p"] < 0.05
    below_conv = F["test_max"]["vvr"]["mean"] < CONV["vvr"]["mean"]
    if better_val and better_test:
        s = "The worst-node cost reduces violations significantly on both day sets"
        s += (", and its test VVR falls below that of conventional VVC" if below_conv else ", but its test VVR remains above that of conventional VVC")
        return s + ". This supports the diagnosis that the averaged cost was a main cause of the residual violations, although the result should be confirmed with a variant defined before inspecting the test data."
    if better_val or better_test:
        return "The improvement is significant on only one of the two day sets, so the evidence that the cost definition is the main cause of the residual violations is suggestive, not conclusive."
    return "The worst-node cost does not significantly change the violation rate, so the residual violations cannot be attributed to the averaged cost definition alone."


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    out = fill(open(src).read())
    open(dst, "w").write(out)
    left = re.findall(r"\{\{.+?\}\}", out)
    print("unfilled:", left)


