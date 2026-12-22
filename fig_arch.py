import matplotlib; matplotlib.use("Agg")
import os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "figs"), exist_ok=True)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, MUTED = "#0b0b0b", "#52514e"
fig, ax = plt.subplots(figsize=(7.16, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
def box(x, y, w, h, txt, ec=INK, fc="white", lw=1.0, ls="-", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", ec=ec, fc=fc, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal")
def arr(x1, y1, x2, y2, c=INK, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=c, lw=0.9, ls=ls))
# execution lane
ax.text(1, 48, "Execution (each device, local information only)", fontsize=8.5, weight="bold", color=INK)
types = [("Regulator\n(per phase)", C1), ("Capacitor", C2), ("PV inverter", C3), ("BESS", C4)]
for k, (t, c) in enumerate(types):
    y = 38 - k * 7.6
    box(1, y, 11, 5.6, t, ec=c, lw=1.4, fs=7)
    box(15, y, 19, 5.6, "local obs. $o_{i,t}$: phase $V$,\nown $P,Q$, device state, time", fs=5.5)
    box(38, y, 13, 5.6, f"actor $\\pi_{{\\theta_{{{['reg','cap','PV','BESS'][k]}}}}}$\nshared per type", fs=6.3)
    box(55, y, 15, 5.6, "device projection\n" + ["tap range / budget", "switching budget", "$\\kappa\\in[0,1]$, circle", "SOC interval, circle"][k], fs=6.0)
    if k >= 2:
        box(73, y, 12, 5.6, "voltage screen\n(12), local table", fs=5.8)
        arr(70.3, y + 2.8, 72.7, y + 2.8); arr(85.3, y + 2.8, 88, y + 2.8)
    else:
        arr(70.3, y + 2.8, 88, y + 2.8)
    arr(12.3, y + 2.8, 14.7, y + 2.8); arr(34.3, y + 2.8, 37.7, y + 2.8); arr(51.3, y + 2.8, 54.7, y + 2.8)
box(88.5, 15.2, 10.5, 28.4, "feeder\n(OpenDSS,\nper-phase\nunbalanced\npower flow)", fs=7)
# training lane
ax.add_patch(FancyBboxPatch((1, 0.6), 97.5, 9.0, boxstyle="round,pad=0.2,rounding_size=0.8", ec=MUTED, fc="#f4f4f2", lw=0.9, ls="--"))
ax.text(2, 7.9, "Training only (centralized)", fontsize=8, weight="bold", color=MUTED)
box(3, 1.4, 23, 4.6, "global state $s_t$\n(all phase voltages, devices)", fs=6.5, fc="#f4f4f2")
box(29, 1.4, 25, 4.6, "critic: $V_\\phi(s)$ + cost heads\n$V^C_{\\phi,k}(s)$, GAE", fs=6.5, fc="#f4f4f2")
box(57, 1.4, 21, 4.6, "clipped Lagrangian (9)\n+ dual update (10): $\\lambda_V$", fs=6.5, fc="#f4f4f2")
box(81, 1.4, 16.5, 4.6, "central sensitivities\n(FD, every $T_s$)", fs=6.5, fc="#f4f4f2")
arr(26.3, 3.7, 28.7, 3.7, MUTED); arr(54.3, 3.7, 56.7, 3.7, MUTED)
arr(44.5, 10.0, 44.5, 14.8, MUTED, "--")
ax.text(45.5, 11.6, "policy update", fontsize=6.5, color=MUTED)
fig.savefig("runs/figs/fig1_architecture.png", dpi=300, bbox_inches="tight"); print("ok")
