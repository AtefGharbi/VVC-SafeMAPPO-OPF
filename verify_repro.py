"""Verify the supplementary archive: (1) it contains code, feeder models,
configurations, checkpoints and raw per-run results for Tables 6-10;
(2) re-running analysis.py from the archive reproduces results.json;
(3) re-evaluating stored checkpoints with the archived code reproduces the
stored per-day metrics exactly."""
import zipfile, tempfile, subprocess, json, os, sys, glob
import numpy as np

ZIP = sys.argv[1]
tmp = tempfile.mkdtemp(prefix="verify_")
zipfile.ZipFile(ZIP).extractall(tmp)
code = os.path.dirname(glob.glob(os.path.join(tmp, "**", "mappo.py"), recursive=True)[0])
runs = os.path.join(code, "runs")
REF = json.load(open(os.path.join(runs, "results.json")))     # as shipped, before re-running
report = {}
need = [os.path.join(code, n) for n in ("vvcenv.py", "mappo.py", "baselines.py", "feeders.py", "data/ieee34/ieee34Mod1.dss",
        "data/ieee123/IEEE123Master.dss", "data/LS_PhaseA.txt", "run_train.py", "jobs_main.txt")] + \
       [os.path.join(runs, n) for n in ("main/ieee34_baselines_test.json", "main/ieee34_matched_test.json", "ieee123/ieee123_baselines_test.json")]
report["missing_files"] = [n for n in need if not os.path.exists(n)]
cnt = {}
for d in ("main", "ieee123", "long"):
    js = glob.glob(os.path.join(runs, d, "*_s*.json")); pts = glob.glob(os.path.join(runs, d, "*_s*.pt"))
    cnt[d] = dict(json=len(js), checkpoints=len(pts),
                  json_without_checkpoint=[os.path.basename(j) for j in js if not os.path.exists(j[:-5] + ".pt")])
report["runs"] = cnt
# (2) re-run analysis inside the archive
r = subprocess.run([sys.executable, "analysis.py"], cwd=code, capture_output=True, text=True)
new = json.load(open(os.path.join(runs, "results.json")))
diffs = []
for grp in ("learned", "baselines"):
    for k, v in REF[grp].items():
        for m in ("vvr", "loss_mwh", "lost", "taps", "maxdev", "inv_viol", "soc_viol"):
            a, b = v[m]["mean"], new[grp][k][m]["mean"]
            if abs(a - b) > 1e-12:
                diffs.append((grp, k, m, a, b))
report["analysis_mismatches"] = diffs
# (3) re-evaluate checkpoints with the archived code
chk = []
probe = r"""
import sys, json, numpy as np, torch
sys.path.insert(0, '.')
import mappo, profiles
mappo.DET = 'mode'
path = sys.argv[1]
r = json.load(open(path[:-3] + '.json'))
cfg = mappo.Config(**{**r['cfg'], 'budgets': tuple(r['cfg']['budgets'])})
env = mappo.make_env(cfg); pol = mappo.Policy(env, cfg); pol.load_state_dict(torch.load(path))
scen = profiles.test_scenarios()[:8]
ev, _ = mappo.evaluate(pol, scen)
d = max(abs(a[k] - b[k]) for a, b in zip(ev, r['eval'][:8]) for k in ('vvr', 'loss_mwh', 'taps', 'curt_mwh'))
print(json.dumps(dict(file=path.split('/')[-1], max_abs_diff=d)))
"""
for f in ("main/ieee34_full_s0.pt", "main/ieee34_mappo_s3.pt", "main/ieee34_lag_s1.pt", "ieee123/ieee123_full_s0.pt"):
    out = subprocess.run([sys.executable, "-c", probe, os.path.join(runs, f)], cwd=code, capture_output=True, text=True)
    chk.append(json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else dict(file=f, error=out.stderr[-400:]))
report["checkpoint_reevaluation"] = chk
print(json.dumps(report, indent=1))
json.dump(report, open("repro_report.json", "w"), indent=1)
