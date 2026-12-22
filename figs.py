"""figs.py -- manuscript figures from runs/ (requires analysis.py results)."""
import json, os, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import load_runs, RUNS, FIG

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7.5, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#0b0b0b", "grid.color": "#e4e3df", "grid.linewidth": 0.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})
COL = {"full": "#2a78d6", "mappo": "#eb6834", "ppo": "#1baf7a"}
LS = {"full": "-", "mappo": "--", "ppo": "-."}
LAB = {"full": "Safe MAPPO", "mappo": "MAPPO (unconstr.)", "ppo": "Single-agent PPO"}
GREY = "#8a8985"
R = json.load(open(os.path.join(RUNS, "results.json")))
runs = load_runs(os.path.join(RUNS, "main"))


def smooth(x, w=25):
    k = np.ones(w) / w
    return np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def fig_training():
    keys = [("ret", "Episode return"), ("vvr", "Training VVR (%)"), ("cV", r"Voltage cost $\hat J_{C_V}$"),
            ("lamV", r"Multiplier $\lambda_V$"), ("proj_rate", "Projected PV/BESS actions (%)"), ("taps", "Tap operations / day")]
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 3.6))
    for ax, (k, lab) in zip(axs.flat, keys):
        for v in ("full", "mappo", "ppo"):
            if v not in runs:
                continue
            X = np.array([[h[k] for h in r["hist"]] for r in runs[v]], float)
            if k in ("vvr", "proj_rate"):
                X = X * 100
            S = np.array([smooth(x) for x in X])
            m = S.mean(0); n = len(S)
            ci = 2.262 * S.std(0, ddof=1) / np.sqrt(n) if n > 1 else 0 * m
            it = np.arange(len(m))
            ax.plot(it, m, color=COL[v], ls=LS[v], lw=1.2, label=f"{LAB[v]} (n={n})")
            ax.fill_between(it, m - ci, m + ci, color=COL[v], alpha=0.18, lw=0)
        if k == "cV":
            ax.axhline(0.005, color=GREY, lw=0.8, ls=":"); ax.text(len(m) * 0.62, 0.007, "budget $d_V$", color=GREY, fontsize=6.5)
            ax.set_yscale("log")
        if k == "ret":
            ax.set_ylim(bottom=-120)
        if k == "vvr":
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=7.5, loc="left"); ax.grid(True, axis="y")
        ax.set_xlabel("Iteration")
    axs[0, 0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_training.png"), dpi=300)


def fig_comparison():
    B = R["baselines"]; L = R["learned"]
    items = [("No control", B["No control"], None), ("Conventional", B["Conventional VVC"], None),
             ("CPIR", B["Centralised OPF (oracle)"], None)]
    for v in ("ppo", "mappo", "full"):
        if v in L:
            items.append((LAB[v].replace(" (", "\n("), L[v], v))
    mets = [("vvr", "VVR (%)", 100), ("lost", "Lost energy (MWh/day)", 1), ("loss_mwh", "Losses (MWh/day)", 1), ("taps", "Tap operations / day", 1)]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.4))
    for ax, (m, lab, sc) in zip(axs, mets):
        for j, (nm, s, v) in enumerate(items):
            c = COL.get(v, GREY)
            y = s[m]["mean"] * sc
            ax.bar(j, y, color=c, width=0.7, alpha=0.9 if v else 0.55)
            if v:
                pts = np.array(s[m]["seeds"]) * sc
                ax.scatter(j + np.linspace(-0.18, 0.18, len(pts)), pts, s=5, color="#0b0b0b", zorder=3, lw=0)
                ax.errorbar(j, y, yerr=s[m]["ci"] * sc, color="#0b0b0b", lw=0.8, capsize=2)
        ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items], rotation=90, fontsize=6)
        ax.set_title(lab, fontsize=7.5, loc="left"); ax.grid(True, axis="y")
        if m == "vvr":
            ax.set_yscale("log"); ax.set_ylim(0.001, 15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_comparison.png"), dpi=300)


def fig_profiles():
    """Per-phase min/max envelope over the day for a peak-load test day."""
    names = json.load(open(os.path.join(RUNS, "main", "ieee34_baselines_test.json")))["node_names"]
    idx = R["subsets"]["peak_load"]["idx"][0]
    day = R["subsets"]["peak_load"]["days"][0]
    sets = [("No control", "No"), ("Conventional", "Conventional"), ("CPIR (perfect inform.)", "Centralised"), ("Safe MAPPO (seed 0)", "full_s0")]
    ph = np.array([n.split(".")[1] for n in names])
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.2), sharey=True)
    hours = (np.arange(48) + 1) * 0.5
    pc = {"1": "#2a78d6", "2": "#eb6834", "3": "#1baf7a"}
    for ax, (nm, f) in zip(axs, sets):
        p = os.path.join(RUNS, "main", f"ieee34_test_V_{f}.npy")
        if not os.path.exists(p):
            continue
        V = np.load(p)[idx]
        for q in "123":
            Vq = V[:, ph == q]
            ls = {"1": "-", "2": "--", "3": ":"}[q]
            ax.plot(hours, Vq.min(1), color=pc[q], lw=1.0, ls=ls, label=f"phase {'abc'[int(q) - 1]}")
            ax.plot(hours, Vq.max(1), color=pc[q], lw=1.0, ls=ls)
        ax.axhspan(0.95, 1.05, color="#f1f0ec", zorder=0)
        ax.axhline(0.95, color="#52514e", lw=0.6); ax.axhline(1.05, color="#52514e", lw=0.6)
        ax.set_title(nm, fontsize=7.5, loc="left"); ax.set_xlabel("Hour"); ax.set_xticks([0, 6, 12, 18, 24])
    axs[0].set_ylabel("Phase-node voltage (p.u.)"); axs[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_profiles.png"), dpi=300)
    return day


def fig_ablation():
    L = R["learned"]
    order = [("mappo", "MAPPO"), ("proj", "+proj."), ("lag", "+Lagr."), ("screen", "+screen"), ("proj_lag", "+proj.+Lagr."),
             ("full", "Full"), ("fbc", "Full, FBC"), ("gc1", r"Full, $\gamma_c$=1"), ("ppo", "Single-agent")]
    order = [o for o in order if o[0] in L]
    mets = [("vvr", "VVR (%)", 100), ("lost", "Lost energy (MWh/day)", 1), ("taps", "Taps / day", 1), ("inv_viol", "Inverter overload", 1)]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.3))
    for ax, (m, lab, sc) in zip(axs, mets):
        for j, (v, nm) in enumerate(order):
            s = L[v][m]
            c = COL.get(v, "#6250d6" if v in ("fbc", "gc1") else GREY)
            ax.bar(j, s["mean"] * sc, color=c, width=0.7, alpha=0.85)
            ax.errorbar(j, s["mean"] * sc, yerr=s["ci"] * sc, color="#0b0b0b", lw=0.8, capsize=2)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([o[1] for o in order], rotation=90, fontsize=6)
        ax.set_title(lab, fontsize=7.5, loc="left"); ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_ablation.png"), dpi=300)


if __name__ == "__main__":
    fig_training(); fig_comparison(); fig_ablation()
    try:
        print("profile day", fig_profiles())
    except Exception as e:
        print("profiles skipped", e)


def fig_long():
    p = os.path.join(RUNS, "long.json")
    if not os.path.exists(p):
        return
    H = json.load(open(p))["hist"]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9))
    for ax, (k, lab, sc) in zip(axs, [("ret", "Episode return", 1), ("vvr", "Training VVR (%)", 100), ("lamV", r"Multiplier $\lambda_V$", 1)]):
        x = np.array(H[k]) * sc
        ax.plot(np.arange(len(x)), smooth(x), color=COL["full"], lw=1.0)
        ax.axvline(1000, color=GREY, ls="--", lw=0.8)
        ax.set_title(lab, fontsize=7.5, loc="left"); ax.set_xlabel("Iteration"); ax.grid(True, axis="y")
        if k == "vvr":
            ax.set_yscale("log")
        if k == "ret":
            ax.set_ylim(bottom=-120)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_long.png"), dpi=300)


if __name__ == "__main__":
    fig_long()
