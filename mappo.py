"""
mappo.py -- Safe MAPPO (Algorithm 1) and its ablations / single-agent PPO.

Flags (Config):
  lag      : Lagrangian primal-dual handling of the expected average costs
  proj     : device-level projection of executed actions (env flag)
  screen   : 'central' | 'none'  voltage-sensitivity screen (env flag)
  fbc      : feasible-by-construction continuous action maps (47b)-(47c)
  gamma_c  : discount of the cost critics (gamma or 1.0)
  central  : single-agent PPO with one centralised actor on the global state

PPO ratios and log-probabilities are always evaluated at the RAW sampled
action (unit-interval / categorical index); the projected/screened action is
part of the induced environment (Section 4.5).
"""
from __future__ import annotations
import time, json, math
from dataclasses import dataclass, asdict, field
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Beta

import profiles
import vvcenv

torch.set_num_threads(1)
TYPES = ("reg", "cap", "pv", "bess")
DET = "mode"     # deterministic Beta action: 'mode' (consistent with categorical argmax) or 'mean'


def beta_det(dd):
    if DET == "mean":
        return dd.mean
    a, b = dd.concentration1, dd.concentration0
    den = a + b - 2.0
    mode = torch.where(den > 1e-6, (a - 1.0) / den.clamp_min(1e-6), dd.mean)
    return mode.clamp(1e-4, 1 - 1e-4)


@dataclass
class Config:
    feeder: str = "ieee34"
    seed: int = 0
    iters: int = 400
    eps_per_iter: int = 4
    lag: bool = True
    proj: bool = True
    screen: str = "central"
    fbc: bool = False
    gamma: float = 0.99
    gamma_c: float = 0.99
    lam_gae: float = 0.95
    clip: float = 0.2
    epochs: int = 5
    minibatches: int = 4
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad: float = 0.5
    eta_lambda: float = 0.1
    dual: str = "ascent"          # 'ascent' (eq. 10) or 'pid' (PID Lagrangian, integral anti-windup)
    pid_kp: float = 1.0
    pid_ki: float = 0.05
    pid_imax: float = 40.0
    budgets: tuple = (0.005, 0.0, 0.0)
    hidden: int = 64
    critic_hidden: int = 128
    central: bool = False
    cost_mode: str = "mean"
    tag: str = "full"


# ---------------------------------------------------------------- observations
def _vfeat(v):
    v = np.asarray(v, float)
    if len(v) < 3:
        v = np.resize(v, 3)
    return (v[:3] - 1.0) / 0.05


class ObsBuilder:
    def __init__(self, env):
        self.env = env
        self.type_agents = {k: [j for j, (tp, _) in enumerate(env.agents) if tp == k] for k in TYPES}
        self.n_of = {k: len(v) for k, v in self.type_agents.items()}

    def local(self, prev):
        """Returns {type: (n_type, d_type) array} of local observations."""
        e = self.env
        tt = 2 * math.pi * e.t / vvcenv.T
        tf = [math.sin(tt), math.cos(tt)]
        out = {}
        for k in TYPES:
            rows = []
            for m, j in enumerate(self.type_agents[k]):
                _, i = e.agents[j]
                oh = np.eye(max(self.n_of[k], 1))[m]
                if k == "reg":
                    v = e.V[e.reg_nodes[i]]
                    pf, qf = e.be.reg_flow(i)
                    f = [e.tap[i] / e.tap_rng, e.tap_ops[i] / e.spec["n_tap_max"], prev[j], pf, qf]
                elif k == "cap":
                    v = e.V[e.cap_nodes[i]]
                    pl, ql = e.be.bus_load(e.spec["caps"][i]["bus"])
                    f = [e.cap[i], e.cap_ops[i] / e.spec["n_cap_max"], pl * 5, ql * 5]
                elif k == "pv":
                    d = e.ders[i]; S = d["S"]
                    v = e.V[e.der_nodes[i]]
                    pa = e.p_avail[i]
                    pl, ql = e.be.bus_load(d["bus"])
                    hr = math.sqrt(max(S * S - e.P[i] ** 2, 0)) - abs(e.Q[i])
                    f = [pa / S, e.P[i] / S, e.Q[i] / S, hr / S, pl * 5, ql * 5]
                else:
                    d = e.ders[i]; S = d["S"]
                    v = e.V[e.der_nodes[i]]
                    lo, hi = e.bess_p_interval(i)
                    pl, ql = e.be.bus_load(d["bus"])
                    f = [e.soc[i], e.P[i] / S, e.Q[i] / S, lo / S, hi / S, pl * 5, ql * 5]
                rows.append(np.concatenate([_vfeat(v), tf, f, oh]))
            out[k] = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 1), np.float32)
        return out

    def global_state(self):
        e = self.env
        tt = 2 * math.pi * e.t / vvcenv.T
        nd = len(e.ders)
        S = np.array([d["S"] for d in e.ders])
        return np.concatenate([
            (e.V - 1.0) / 0.05, e.load[e.t], [e.pv[e.t]], e.tap / e.tap_rng, e.cap,
            e.soc, e.P / S, e.Q / S, [math.sin(tt), math.cos(tt), e.t / vvcenv.T],
            e.tap_ops / e.spec["n_tap_max"], e.cap_ops / e.spec["n_cap_max"]]).astype(np.float32)


# ---------------------------------------------------------------- networks
def mlp(i, h, o, act=nn.Tanh):
    return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, h), act(), nn.Linear(h, o))


def init_prior(layer, kind, d_tap=1):
    """Action-prior initialisation of the output layer: small weights and a
    bias that makes the initial policy hold taps (reg), keep a balanced
    capacitor choice, inject PV without much curtailment (kappa mean ~0.86)
    and keep BESS/PV reactive power and BESS active power centred at zero."""
    with torch.no_grad():
        layer.weight.mul_(0.01)
        layer.bias.zero_()
        if kind == "reg":
            layer.bias[d_tap] = 2.0
        elif kind == "pv":
            # softplus^-1(5) ~ 4.993 -> alpha_kappa = 6, beta_kappa = 1 (+1 offsets)
            layer.bias[0] = 4.993; layer.bias[2] = -10.0
            layer.bias[1] = 0.5413; layer.bias[3] = 0.5413   # alpha=beta=2 for u2
        elif kind == "bess":
            layer.bias[:] = 0.5413


class Actor(nn.Module):
    def __init__(self, kind, d_in, n_out, h, d_tap=1):
        super().__init__()
        self.kind = kind
        self.net = mlp(d_in, h, n_out)
        init_prior(self.net[-1], kind, d_tap)

    def dist(self, x):
        z = self.net(x)
        if self.kind in ("reg", "cap"):
            return Categorical(logits=z)
        a = nn.functional.softplus(z[:, :2]) + 1.0
        b = nn.functional.softplus(z[:, 2:]) + 1.0
        return Beta(a, b)


class Critic(nn.Module):
    def __init__(self, d_in, h, n_cost=3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh())
        self.v = nn.Linear(h, 1)
        self.c = nn.Linear(h, n_cost)

    def forward(self, s):
        z = self.body(s)
        return self.v(z).squeeze(-1), self.c(z)


class CentralActor(nn.Module):
    """Single-agent PPO: one actor on the global state emitting every head."""
    def __init__(self, d_in, env, h):
        super().__init__()
        self.n_reg, self.n_cap, self.n_der = env.n_reg, env.n_cap, len(env.ders)
        self.k = 2 * env.d_tap + 1
        n_out = self.n_reg * self.k + self.n_cap * 2 + self.n_der * 4
        self.net = mlp(d_in, h, n_out)
        last = self.net[-1]
        with torch.no_grad():
            last.weight.mul_(0.01); last.bias.zero_()
            for r in range(self.n_reg):
                last.bias[r * self.k + env.d_tap] = 2.0
            off = self.n_reg * self.k + self.n_cap * 2
            for i, d in enumerate(env.ders):
                b = off + 4 * i
                if d["type"] == "pv":
                    last.bias[b] = 4.993; last.bias[b + 1] = 0.5413; last.bias[b + 2] = -10.0; last.bias[b + 3] = 0.5413
                else:
                    last.bias[b:b + 4] = 0.5413

    def dists(self, s):
        z = self.net(s)
        B = z.shape[0]
        i = 0
        out = {}
        out["reg"] = Categorical(logits=z[:, i:i + self.n_reg * self.k].reshape(B, self.n_reg, self.k)); i += self.n_reg * self.k
        out["cap"] = Categorical(logits=z[:, i:i + self.n_cap * 2].reshape(B, self.n_cap, 2)); i += self.n_cap * 2
        p = z[:, i:].reshape(B, self.n_der, 4)
        out["der"] = Beta(nn.functional.softplus(p[..., :2]) + 1, nn.functional.softplus(p[..., 2:]) + 1)
        return out


# ---------------------------------------------------------------- action map
def to_command(env, raw, fbc):
    """raw: {'reg': idx(n_reg), 'cap': idx(n_cap), 'der': u(n_der,2)} -> env command."""
    dtap = np.asarray(raw["reg"], int) - env.d_tap
    cap = np.asarray(raw["cap"], int)
    pq = np.zeros((len(env.ders), 2))
    for i, d in enumerate(env.ders):
        u1, u2 = raw["der"][i]
        S = d["S"]
        if d["type"] == "pv":
            pa = env.next_p_avail(i)
            p = u1 * pa
            qmax = math.sqrt(max(S * S - p * p, 0)) if fbc else S
            q = (2 * u2 - 1) * qmax
        else:
            if fbc:
                lo, hi = env.bess_p_interval(i)
                p = lo + u1 * (hi - lo)
                q = (2 * u2 - 1) * math.sqrt(max(S * S - p * p, 0))
            else:
                p = -d["Pmax"] + u1 * 2 * d["Pmax"]
                q = (2 * u2 - 1) * S
        pq[i] = [p, q]
    return dict(dtap=dtap, cap=cap, pq=pq)


# ---------------------------------------------------------------- policy
class Policy:
    def __init__(self, env, cfg: Config):
        self.env, self.cfg = env, cfg
        self.ob = ObsBuilder(env)
        env.reset(profiles.TRAIN_DAYS[0])
        o = self.ob.local(np.zeros(env.n_agents))
        s = self.ob.global_state()
        self.critic = Critic(len(s), cfg.critic_hidden)
        if cfg.central:
            self.cactor = CentralActor(len(s), env, cfg.critic_hidden)
            aparams = list(self.cactor.parameters())
        else:
            self.actors = {}
            for k in TYPES:
                if self.ob.n_of[k] == 0:
                    continue
                n_out = (2 * env.d_tap + 1) if k == "reg" else 2 if k == "cap" else 4
                self.actors[k] = Actor(k, o[k].shape[1], n_out, cfg.hidden, env.d_tap)
            aparams = [p for a in self.actors.values() for p in a.parameters()]
        self.opt_a = torch.optim.Adam(aparams, lr=cfg.lr_actor)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.n_params = sum(p.numel() for p in aparams) + sum(p.numel() for p in self.critic.parameters())

    def state_dict(self):
        d = {"critic": self.critic.state_dict()}
        if self.cfg.central:
            d["cactor"] = self.cactor.state_dict()
        else:
            d.update({f"actor_{k}": a.state_dict() for k, a in self.actors.items()})
        return d

    def load_state_dict(self, d):
        self.critic.load_state_dict(d["critic"])
        if self.cfg.central:
            self.cactor.load_state_dict(d["cactor"])
        else:
            for k, a in self.actors.items():
                a.load_state_dict(d[f"actor_{k}"])

    @torch.no_grad()
    def act(self, obs, s, deterministic=False):
        """Returns raw action dict, per-type raw arrays, log-probs per agent."""
        env = self.env
        raw = {"reg": np.zeros(env.n_reg, int), "cap": np.zeros(env.n_cap, int),
               "der": np.zeros((len(env.ders), 2))}
        logp = np.zeros(env.n_agents, np.float32)
        store = {}
        if self.cfg.central:
            ds = self.cactor.dists(torch.as_tensor(s)[None])
            for key in ("reg", "cap", "der"):
                dd = ds[key]
                if deterministic:
                    a = dd.probs.argmax(-1) if key != "der" else beta_det(dd)
                else:
                    a = dd.sample()
                if key == "der":
                    a = a.clamp(1e-4, 1 - 1e-4)
                lp = dd.log_prob(a)
                if key == "der":
                    lp = lp.sum(-1)
                store[key] = a[0].numpy()
                raw[key] = a[0].numpy()
                store["logp_" + key] = lp[0].numpy()
            logp_total = float(sum(store["logp_" + k].sum() for k in ("reg", "cap", "der")))
            return raw, store, logp_total
        der_pos = {i: n for n, i in enumerate(range(len(env.ders)))}
        for k, actor in self.actors.items():
            x = torch.as_tensor(obs[k])
            dd = actor.dist(x)
            if deterministic:
                a = dd.probs.argmax(-1) if k in ("reg", "cap") else beta_det(dd)
            else:
                a = dd.sample()
            if k in ("pv", "bess"):
                a = a.clamp(1e-4, 1 - 1e-4)
                lp = dd.log_prob(a).sum(-1)
            else:
                lp = dd.log_prob(a)
            a = a.numpy(); lp = lp.numpy()
            store[k] = a
            store["logp_" + k] = lp
            for m, j in enumerate(self.ob.type_agents[k]):
                _, i = env.agents[j]
                if k == "reg":
                    raw["reg"][i] = a[m]
                elif k == "cap":
                    raw["cap"][i] = a[m]
                else:
                    raw["der"][i] = a[m]
        return raw, store, None

    def prev_feature(self, raw):
        env = self.env
        f = np.zeros(env.n_agents)
        for j, (tp, i) in enumerate(env.agents):
            if tp == "reg":
                f[j] = (raw["reg"][i] - env.d_tap) / max(env.d_tap, 1)
        return f


# ---------------------------------------------------------------- rollout
def make_env(cfg, sens_table=None, screen=None):
    return vvcenv.VVCEnv(cfg.feeder, projection=cfg.proj,
                         screen=cfg.screen if screen is None else screen, sens_table=sens_table,
                         cost_mode=getattr(cfg, "cost_mode", "mean"))


def rollout_episode(env, pol, day, pv_day=None, deterministic=False, record=False):
    cfg = pol.cfg
    env.reset(day, pv_day)
    prev = np.zeros(env.n_agents)
    buf = dict(obs={k: [] for k in TYPES}, act={k: [] for k in TYPES}, logp={k: [] for k in TYPES},
               s=[], r=[], c=[], info=[], clp=[])
    Vtr = []
    for t in range(vvcenv.T):
        obs = pol.ob.local(prev)
        s = pol.ob.global_state()
        raw, store, lpt = pol.act(obs, s, deterministic)
        cmd = to_command(env, raw, cfg.fbc)
        r, c, done, info = env.step(cmd)
        info["r"] = r
        prev = pol.prev_feature(raw)
        buf["s"].append(s); buf["r"].append(r); buf["c"].append(c); buf["info"].append(info)
        if cfg.central:
            for k in ("reg", "cap", "der"):
                buf["act"].setdefault("c_" + k, []).append(store[k])
                buf["logp"].setdefault("c_" + k, []).append(store["logp_" + k])
            buf["clp"].append(lpt)
        else:
            for k in pol.actors:
                buf["obs"][k].append(obs[k]); buf["act"][k].append(store[k]); buf["logp"][k].append(store["logp_" + k])
        if record:
            Vtr.append(env.V.copy())
    buf["s_last"] = pol.ob.global_state()
    buf["stats"] = dict(env.stats)
    if record:
        buf["V"] = np.array(Vtr)
    return buf


def gae(rew, val, gamma, lam):
    T_ = len(rew)
    adv = np.zeros(T_, np.float32)
    last = 0.0
    for t in reversed(range(T_)):
        nv = val[t + 1] if t + 1 < T_ else 0.0   # terminal at end of day
        delta = rew[t] + gamma * nv - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val[:T_]


# ---------------------------------------------------------------- training
def train(cfg: Config, log_every=10, out_prefix=None, verbose=True):
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = make_env(cfg)
    pol = Policy(env, cfg)
    lam = np.zeros(3)
    integ = np.zeros(3)
    budgets = np.array(cfg.budgets)
    hist = []
    t0 = time.time()
    for it in range(cfg.iters):
        bufs = [rollout_episode(env, pol, int(rng.choice(profiles.TRAIN_DAYS))) for _ in range(cfg.eps_per_iter)]
        # ---- critic values & advantages
        S_all, ADV, ADVc, RET, RETc = [], [], [], [], []
        with torch.no_grad():
            for b in bufs:
                S = torch.as_tensor(np.array(b["s"]))
                v, vc = pol.critic(S)
                v = v.numpy(); vc = vc.numpy()
                a, ret = gae(np.array(b["r"], np.float32), v, cfg.gamma, cfg.lam_gae)
                C = np.array(b["c"], np.float32)
                ac = np.zeros_like(C); rc = np.zeros_like(C)
                for k in range(3):
                    ac[:, k], rc[:, k] = gae(C[:, k], vc[:, k], cfg.gamma_c, cfg.lam_gae)
                S_all.append(S); ADV.append(a); ADVc.append(ac); RET.append(ret); RETc.append(rc)
        S_all = torch.cat(S_all)
        ADV = np.concatenate(ADV); ADVc = np.concatenate(ADVc)
        RET = torch.as_tensor(np.concatenate(RET)); RETc = torch.as_tensor(np.concatenate(RETc))
        advn = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        advc = (ADVc - ADVc.mean(0)) / (ADVc.std(0) + 1e-8)
        active = lam > 0 if cfg.lag else np.zeros(3, bool)
        Ntot = len(ADV)
        # ---- per-sample tensors
        if cfg.central:
            acts = {k: torch.as_tensor(np.concatenate([np.array(b["act"]["c_" + k]) for b in bufs])) for k in ("reg", "cap", "der")}
            old = torch.as_tensor(np.concatenate([np.array(b["clp"]) for b in bufs]), dtype=torch.float32)
        else:
            data = {}
            for k in pol.actors:
                O = np.concatenate([np.array(b["obs"][k]) for b in bufs])        # (N, n_k, d)
                A = np.concatenate([np.array(b["act"][k]) for b in bufs])
                L = np.concatenate([np.array(b["logp"][k]) for b in bufs])
                data[k] = (torch.as_tensor(O), torch.as_tensor(A), torch.as_tensor(L))
        advn_t = torch.as_tensor(advn, dtype=torch.float32)
        advc_t = torch.as_tensor(advc, dtype=torch.float32)
        lam_t = torch.as_tensor(lam * active, dtype=torch.float32)
        for ep in range(cfg.epochs):
            perm = torch.as_tensor(rng.permutation(Ntot))
            for mb in torch.chunk(perm, cfg.minibatches):
                aR = advn_t[mb]; aC = advc_t[mb]
                loss_a = 0.0; ent = 0.0
                def surr(ratio, aR, aC):
                    lR = torch.min(ratio * aR, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * aR)
                    tot = lR
                    for k in range(3):
                        if lam_t[k] > 0:
                            lC = torch.max(ratio * aC[..., k], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * aC[..., k])
                            tot = tot - lam_t[k] * lC
                    return tot / (1.0 + lam_t.sum())
                if cfg.central:
                    ds = pol.cactor.dists(S_all[mb])
                    lp = (ds["reg"].log_prob(acts["reg"][mb]).sum(-1) + ds["cap"].log_prob(acts["cap"][mb]).sum(-1)
                          + ds["der"].log_prob(acts["der"][mb].float()).sum((-1, -2)))
                    ratio = torch.exp(lp - old[mb])
                    loss_a = -surr(ratio, aR, aC).mean()
                    ent = (ds["reg"].entropy().sum(-1) + ds["cap"].entropy().sum(-1) + ds["der"].entropy().sum((-1, -2))).mean()
                else:
                    for k, actor in pol.actors.items():
                        O, A, L = data[k]
                        Ob = O[mb]; n_k = Ob.shape[1]
                        dd = actor.dist(Ob.reshape(-1, Ob.shape[-1]))
                        Ab = A[mb].reshape(-1, *A.shape[2:])
                        lp = dd.log_prob(Ab.float() if k in ("pv", "bess") else Ab)
                        if k in ("pv", "bess"):
                            lp = lp.sum(-1)
                        ratio = torch.exp(lp - L[mb].reshape(-1))
                        aRr = aR.repeat_interleave(n_k)
                        aCr = aC.repeat_interleave(n_k, dim=0)
                        loss_a = loss_a - surr(ratio, aRr, aCr).mean()
                        e_ = dd.entropy()
                        ent = ent + (e_.sum(-1) if e_.dim() > 1 else e_).mean()
                v, vc = pol.critic(S_all[mb])
                loss_c = ((v - RET[mb]) ** 2).mean() + ((vc - RETc[mb]) ** 2).mean()
                pol.opt_a.zero_grad(); pol.opt_c.zero_grad()
                (loss_a - cfg.ent_coef * ent + cfg.vf_coef * loss_c).backward()
                nn.utils.clip_grad_norm_([p for g in pol.opt_a.param_groups for p in g["params"]], cfg.max_grad)
                nn.utils.clip_grad_norm_(pol.critic.parameters(), cfg.max_grad)
                pol.opt_a.step(); pol.opt_c.step()
        # ---- dual update (undiscounted per-step average cost)
        Jc = np.mean(np.concatenate([np.array(b["c"]) for b in bufs]), 0)
        if cfg.lag:
            if getattr(cfg, "dual", "ascent") == "pid":
                err = Jc - budgets
                integ = np.clip(integ + err, 0.0, cfg.pid_imax)
                lam = np.maximum(0.0, cfg.pid_kp * err + cfg.pid_ki * integ)
            else:
                lam = np.maximum(0.0, lam + cfg.eta_lambda * (Jc - budgets))
        # ---- logging
        infos = [i for b in bufs for i in b["info"]]
        st = {k: sum(b["stats"][k] for b in bufs) for k in bufs[0]["stats"]}
        rec = dict(it=it, ret=float(np.mean([sum(b["r"]) for b in bufs])),
                   vvr=float(np.mean([i["vvr"] for i in infos])),
                   cV=float(Jc[0]), csoc=float(Jc[1]), cinv=float(Jc[2]),
                   lamV=float(lam[0]), lamS=float(lam[1]), lamI=float(lam[2]),
                   loss=float(np.mean([i["loss"] for i in infos])),
                   taps=float(np.mean([i["n_tap"] for i in infos])) * vvcenv.T,
                   proj_rate=st["proj"] / max(st["decisions_cont"], 1),
                   screen_rate=st["screen"] / max(st["decisions_cont"], 1),
                   time=time.time() - t0)
        hist.append(rec)
        if verbose and (it % log_every == 0 or it == cfg.iters - 1):
            print(f"[{cfg.tag} s{cfg.seed}] it {it:4d} ret {rec['ret']:8.2f} vvr {rec['vvr']:.4f} cV {rec['cV']:.4f} "
                  f"lamV {rec['lamV']:.3f} soc {rec['csoc']:.4f} inv {rec['cinv']:.4f} proj {rec['proj_rate']:.3f} "
                  f"scr {rec['screen_rate']:.3f} t {rec['time']:.0f}s", flush=True)
    return pol, hist


# ---------------------------------------------------------------- evaluation
def evaluate(pol, scenarios, screen=None, sens_table=None, record=False):
    cfg = pol.cfg
    env = make_env(cfg, sens_table=sens_table, screen=screen)
    pol.env = env; pol.ob = ObsBuilder(env)
    out = []
    t0 = time.time()
    for (ld, pd) in scenarios:
        b = rollout_episode(env, pol, ld, pd, deterministic=True, record=record)
        out.append(summarize(b["info"], b["stats"], b.get("V")))
    dt = (time.time() - t0) / (len(scenarios) * vvcenv.T)
    return out, dt


def summarize(infos, stats=None, V=None):
    d = dict(
        ret=float(sum(i["r"] if "r" in i else 0 for i in infos)),
        vvr=float(np.mean([i["vvr"] for i in infos])),
        vmin=float(min(i["vmin"] for i in infos)), vmax=float(max(i["vmax"] for i in infos)),
        maxdev=float(max(i["maxdev"] for i in infos)),
        loss_mwh=float(sum(i["loss"] for i in infos) * vvcenv.DT),
        taps=int(sum(i["n_tap"] for i in infos)), caps=int(sum(i["n_cap"] for i in infos)),
        curt_mwh=float(sum(i["curt"] for i in infos) * vvcenv.DT),
        curt_frac=float(sum(i["curt"] for i in infos) / max(sum(i["pav"] for i in infos), 1e-9)),
        soc_viol=float(sum(i["soc_viol"] for i in infos)), inv_viol=float(sum(i["inv_viol"] for i in infos)),
        cV=float(np.mean([i["J"]["C"] for i in infos])),
        Jsum=float(np.mean([-(vvcenv.W["w_V"] * i["J"]["V"] + vvcenv.W["w_L"] * i["J"]["L"] + vvcenv.W["w_S"] * i["J"]["S"]
                               + vvcenv.W["w_C"] * i["J"]["C"] + vvcenv.W["w_curt"] * i["J"]["curt"] + vvcenv.W["w_soc"] * i["J"]["soc"]) for i in infos])),
        viol_steps=int(sum(i["vvr"] > 0 for i in infos)),
    )
    if stats is not None:
        d["proj_rate"] = stats["proj"] / max(stats["decisions_cont"], 1)
        d["screen_rate"] = stats["screen"] / max(stats["decisions_cont"], 1)
    return d
