import json, sys, subprocess, platform, os
import numpy as np, scipy, torch, opendssdirect as odd
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
nr = json.load(open(os.path.join(RUNS, "crosscheck_nr.json")))
rows = ["| Operating point | max \\|V_DistFlow − V_NR\\| (p.u.) | Iterations (DistFlow / NR) |", "|---|---|---|"]
for k, v in nr.items():
    if "receiving" in k:
        continue
    kk = k.replace("Regulator tap +8", "Regulator tap +8 (sending-end NR model)")
    rows.append(f"| {kk} | {v['maxdiff']:.1e} | {v['it_df']} / {v['it_nr']} |")
rk = [k for k in nr if "receiving" in k][0]
rows.append(f"| Regulator tap +8 (receiving-end NR model) | {nr[rk]['maxdiff']:.1e} | {nr[rk]['it_df']} / {nr[rk]['it_nr']} |")
tst = subprocess.run(["git", "-C", os.environ.get("ELECTRICDSS_TST", "electricdss-tst"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
commit = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "TBD"
R = json.load(open(os.path.join(RUNS, "results.json")))
M = dict(tst_commit=tst, commit=commit,
         nr_max=f"{max(v['maxdiff'] for k, v in nr.items() if 'tap' not in k):.1e}",
         nr_reg_recv=f"{nr[rk]['maxdiff']:.1e}", nr_reg_send=f"{nr['Regulator tap +8']['maxdiff']:.1e}",
         nr_table="\n".join(rows), py=platform.python_version(), torch=torch.__version__.split("+")[0], numpy=np.__version__,
         scipy=scipy.__version__, odd=odd.__version__, dsscapi=odd.Basic.Version().split()[4],
         n_params=f"{R['learned']['full']['n_params']:,}")
json.dump(M, open(os.path.join(RUNS, "meta.json"), "w"), indent=1)
print({k: v for k, v in M.items() if k != "nr_table"})
