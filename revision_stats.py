"""Statistics added at the revision stage (primary comparisons with Holm adjustment,
Lagrangian contrasts with 95% CIs, distribution of the daily-outage effect).
Run from the repository root: python revision_stats.py -> runs/revision/results_revision.json
Uses only stored results; no training or simulation is needed."""
import json, os
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261222)
r16 = json.load(open("runs/v16/results_v16.json")); r17 = json.load(open("runs/v17/results_v17.json"))
P = {k: {m: np.array(v) for m, v in r["per_scen"].items()} for k, r in {**r16, **r17}.items() if not k.startswith("_")}
SM = "Safe MAPPO, local-table screen"
out = {}


def paired(a, b, scale=1.0):
    d = (np.asarray(a) - np.asarray(b)) * scale
    nz = d[np.abs(d) > 1e-12 * scale]; r = stats.rankdata(np.abs(nz))
    boot = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
    return dict(mean=d.mean(), boot95=np.percentile(boot, [2.5, 97.5]).tolist(), median=float(np.median(d)),
                q=np.percentile(d, [75, 90, 95]).tolist(), max=d.max(), min=d.min(), n_pos=int((d > 1e-12).sum()),
                n_neg=int((d < -1e-12).sum()), p=float(stats.wilcoxon(a, b).pvalue),
                rbc=float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()), top3=np.sort(d)[-3:][::-1].tolist(),
                share_top3=float(np.sort(d)[-3:].sum() / d.sum()))


# 1. primary comparisons (VVR in %)
prim = {"field conventional": "Conventional VVC", "delayed conventional": "Conventional VVC, matched information", "OPF, delayed": "OPF-matched"}
pr = {k: paired(P[SM]["vvr"], P[v]["vvr"], 100) for k, v in prim.items()}
order = sorted(pr, key=lambda k: pr[k]["p"]); run = 0
for i, k in enumerate(order):
    run = max(run, min(1, (len(order) - i) * pr[k]["p"])); pr[k]["p_holm"] = run
out["primary_vvr"] = pr
out["secondary"] = {k: {m: paired(P[SM][m], P[v][m], 100 if m == "viol_steps" else 1) for m in ("viol_steps", "loss_mwh", "taps")} for k, v in prim.items()}


# 2. Lagrangian contrasts (percentage points of VVR; seed means over the 40 days)
def seeds(v):
    o = []
    for s in range(10):
        f = f"runs/main/ieee34_{v}_s{s}.json"
        if os.path.exists(f):
            o.append(100 * np.mean([e["vvr"] for e in json.load(open(f))["eval"]]))
    return np.array(o)


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False); ci = t.confidence_interval()
    o = dict(na=len(a), nb=len(b), a=a.mean(), b=b.mean(), diff=a.mean() - b.mean(), ci=[ci.low, ci.high], p=float(t.pvalue))
    n = min(len(a), len(b)); t2 = stats.ttest_rel(a[:n], b[:n]); c2 = t2.confidence_interval()
    o["paired_shared_seeds"] = dict(n=n, diff=float((a[:n] - b[:n]).mean()), ci=[c2.low, c2.high], p=float(t2.pvalue)); return o


V = {v: seeds(v) for v in ("mappo", "lag", "proj", "proj_lag", "full", "screen")}
out["contrasts"] = {"Lagrangian without projection": welch(V["lag"], V["mappo"]), "Lagrangian with projection": welch(V["proj_lag"], V["proj"]),
                    "projection without Lagrangian": welch(V["proj"], V["mappo"]), "projection with Lagrangian": welch(V["proj_lag"], V["lag"])}
out["seed_vvr"] = {k: v.tolist() for k, v in V.items()}

# 3. daily outage (VVR, percentage points)
o, m, s = (P[k]["vvr"] for k in ("nom: OPF-matched, 4-h outage per day", "nom: OPF-matched, reliable link", "nom: " + SM))
out["outage"] = {"OPF outage minus OPF reliable": paired(o, m, 100), "OPF outage minus Safe MAPPO": paired(o, s, 100)}
os.makedirs("runs/revision", exist_ok=True)
json.dump(out, open("runs/revision/results_revision.json", "w"), indent=1, default=float)
if __name__ == "__main__":
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))
