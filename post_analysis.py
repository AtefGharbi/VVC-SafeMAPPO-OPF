"""
post_analysis.py -- per-phase voltage analysis and voltage-screen accuracy on
the held-out test scenarios (IEEE 34).  Writes runs/phase.json and
runs/screen_acc.json.
"""
import json, os, glob
import numpy as np
import torch
import mappo, profiles, vvcenv, run_train

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "runs"))
MAIN = os.path.join(RUNS, "main")
TOL = vvcenv.VTOL


def zone(node):
    b = node.split(".")[0]
    if b in ("800", "802", "806", "808", "810", "812", "814"):
        return "upstream of Reg1"
    if b in ("888", "890"):
        return "4.16-kV lateral (888-890)"
    if b in ("852r", "832", "858", "864", "834", "842", "844", "846", "848", "860", "836", "840", "862", "838"):
        return "downstream of Reg2"
    return "between Reg1 and Reg2"


def phase_stats(Vs, names):
    """Vs: (n_scen, T, n_nodes)."""
    names = np.array(names)
    bad = (Vs > vvcenv.V_MAX + TOL) | (Vs < vvcenv.V_MIN - TOL)
    out = dict(per_phase_vvr=float(bad.mean()))
    ph = np.array([n.split(".")[1] for n in names])
    for p in "123":
        out[f"vvr_phase_{'abc'[int(p) - 1]}"] = float(bad[:, :, ph == p].mean())
    # phase-averaged bus voltages (the V12 metric)
    buses = sorted(set(n.split(".")[0] for n in names))
    avg = np.stack([Vs[:, :, [k for k, n in enumerate(names) if n.split(".")[0] == b]].mean(-1) for b in buses], -1)
    out["phase_avg_vvr"] = float(((avg > vvcenv.V_MAX + TOL) | (avg < vvcenv.V_MIN - TOL)).mean())
    out["n_nodes"] = int(len(names)); out["n_buses"] = len(buses)
    z = np.array([zone(n) for n in names])
    out["zone_share"] = {zz: float(bad[:, :, z == zz].sum() / max(bad.sum(), 1)) for zz in sorted(set(z))}
    out["under_share"] = float((Vs < vvcenv.V_MIN - TOL).sum() / max(bad.sum(), 1))
    out["zone_nodes"] = {zz: int((z == zz).sum()) for zz in sorted(set(z))}
    return out


def eval_policy_record(variant, seed, screen=None, table=None, hook=None):
    cfg = mappo.Config(**run_train.VARIANTS[variant])
    env = mappo.make_env(cfg, sens_table=table, screen=screen)
    pol = mappo.Policy(env, cfg)
    pol.load_state_dict(torch.load(os.path.join(MAIN, f"ieee34_{variant}_s{seed}.pt")))
    pol.env = env; pol.ob = mappo.ObsBuilder(env)
    Vs = []
    for ld, pd in profiles.test_scenarios():
        b = mappo.rollout_episode(env, pol, ld, pd, deterministic=True, record=True)
        Vs.append(b["V"])
    return np.array(Vs), env


def main():
    names = json.load(open(os.path.join(MAIN, "ieee34_baselines_test.json")))["node_names"]
    out = {}
    for nm, f in (("No control", "No"), ("Conventional VVC", "Conventional"), ("Centralised OPF (oracle)", "Centralised")):
        Vs = np.load(os.path.join(MAIN, f"ieee34_test_V_{f}.npy"))
        out[nm] = phase_stats(Vs, names)
    seeds = sorted(int(p.split("_s")[-1][:-3]) for p in glob.glob(os.path.join(MAIN, "ieee34_full_s*.pt")))
    for v in ("full", "mappo"):
        sl = sorted(int(p.split("_s")[-1][:-3]) for p in glob.glob(os.path.join(MAIN, f"ieee34_{v}_s*.pt")))
        per = []
        for s in sl:
            Vs, env = eval_policy_record(v, s)
            per.append(phase_stats(Vs, names))
            if v == "full" and s == sl[0]:
                np.save(os.path.join(MAIN, "ieee34_test_V_full_s0.npy"), Vs.astype(np.float32))
        agg = {k: float(np.mean([p[k] for p in per])) for k in per[0] if isinstance(per[0][k], float)}
        agg["zone_share"] = {z: float(np.mean([p["zone_share"][z] for p in per])) for z in per[0]["zone_share"]}
        out[v] = agg
    json.dump(out, open(os.path.join(RUNS, "phase.json"), "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("per_phase_vvr", "phase_avg_vvr", "under_share")} for k, v in out.items()}, indent=1))

    # ---------------- screen accuracy (full policy, central screen, seed 0)
    cfg = mappo.Config(**run_train.VARIANTS["full"])
    res = {}
    from sens_table import SensTable
    tab = SensTable.load(os.path.join(MAIN, "sens_table_ieee34.pkl"))
    for mode in ("central", "table"):
        errs, own_err, viol_missed, viol_total = [], [], 0, 0
        for s in seeds[:3]:
            env = mappo.make_env(cfg, sens_table=tab, screen=mode)
            pol = mappo.Policy(env, cfg)
            pol.load_state_dict(torch.load(os.path.join(MAIN, f"ieee34_full_s{s}.pt")))
            pol.env = env; pol.ob = mappo.ObsBuilder(env)
            for ld, pd in profiles.test_scenarios():
                env.reset(ld, pd); prev = np.zeros(env.n_agents)
                for t in range(vvcenv.T):
                    obs = pol.ob.local(prev); st = pol.ob.global_state()
                    raw, store, _ = pol.act(obs, st, True)
                    cmd = mappo.to_command(env, raw, cfg.fbc)
                    V0 = env.V.copy(); P0, Q0 = env.P.copy(), env.Q.copy()
                    coef = [env.local_sens(i) for i in range(len(env.ders))]
                    env.step(cmd)
                    prev = pol.prev_feature(raw)
                    for i in range(len(env.ders)):
                        nodes = env.der_nodes[i]
                        vh = V0[nodes] + coef[i][0] * (env.P[i] - P0[i]) + coef[i][1] * (env.Q[i] - Q0[i])
                        va = env.V[nodes]
                        errs.extend((va - vh).tolist())
                        actual_bad = (va > vvcenv.V_MAX + TOL) | (va < vvcenv.V_MIN - TOL)
                        pred_ok = (vh <= vvcenv.V_MAX) & (vh >= vvcenv.V_MIN)
                        viol_total += int(actual_bad.sum()); viol_missed += int((actual_bad & pred_ok).sum())
        e = np.abs(np.array(errs))
        res[mode] = dict(mae=float(e.mean()), p95=float(np.quantile(e, 0.95)), max=float(e.max()),
                         own_bus_viol=viol_total, missed=viol_missed, n=int(len(e)))
    json.dump(res, open(os.path.join(RUNS, "screen_acc.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
