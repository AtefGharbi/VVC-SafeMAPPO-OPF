"""Offline local sensitivity table (decentralised execution of the voltage screen).

For each DER agent, the own-bus sensitivities dV/dP and dV/dQ are computed
offline with the simulator over the TRAINING days (conventional controller
trajectories, coefficient evaluated at every step) and regressed by least
squares on features each agent can measure locally:
    [1, mean own-bus voltage - 1, own net P injection, own net Q injection].
At execution the agent evaluates the regression with its own measurements:
no communication and no central model is needed.
"""
import numpy as np, pickle


class SensTable:
    def __init__(self, coefP, coefQ, r2):
        self.coefP, self.coefQ, self.r2 = coefP, coefQ, r2

    def predict(self, i, x):
        return x @ self.coefP[i], x @ self.coefQ[i]

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["coefP"], d["coefQ"], d["r2"])


def build(feeder, days, test_days=None):
    import vvcenv, baselines as B
    env = vvcenv.VVCEnv(feeder, projection=True, screen="none")
    ctrl = B.Conventional()
    nd = len(env.ders)

    def collect(dlist):
        X = [[] for _ in range(nd)]; YP = [[] for _ in range(nd)]; YQ = [[] for _ in range(nd)]
        for d in dlist:
            ld, pd = d if isinstance(d, tuple) else (d, d)
            env.set_native(env.be.kind == "opendss")
            env.reset(ld, pd)
            for t in range(vvcenv.T):
                B.run_conventional_step(env, ctrl)
                env.set_native(False)
                env._refresh_sens()
                env.set_native(env.be.kind == "opendss")
                for i in range(nd):
                    X[i].append(env.local_features(i))
                    YP[i].append(env.sens[0][i]); YQ[i].append(env.sens[1][i])
        env.set_native(False)
        return [np.array(x) for x in X], [np.array(y) for y in YP], [np.array(y) for y in YQ]

    X, YP, YQ = collect(days)
    cP = [np.linalg.lstsq(X[i], YP[i], rcond=None)[0] for i in range(nd)]
    cQ = [np.linalg.lstsq(X[i], YQ[i], rcond=None)[0] for i in range(nd)]
    r2 = {}
    if test_days is not None:
        Xt, YPt, YQt = collect(test_days)
        def R2(y, yh):
            return float(1 - ((y - yh) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
        def mape(y, yh):
            return float(np.mean(np.abs(y - yh) / np.abs(y)))
        r2 = dict(P=[R2(YPt[i], Xt[i] @ cP[i]) for i in range(nd)], Q=[R2(YQt[i], Xt[i] @ cQ[i]) for i in range(nd)],
                  mapeP=[mape(YPt[i], Xt[i] @ cP[i]) for i in range(nd)], mapeQ=[mape(YQt[i], Xt[i] @ cQ[i]) for i in range(nd)],
                  const_mapeP=[mape(YPt[i], np.tile(YP[i].mean(0), (len(YPt[i]), 1))) for i in range(nd)],
                  const_mapeQ=[mape(YQt[i], np.tile(YQ[i].mean(0), (len(YQt[i]), 1))) for i in range(nd)])
    return SensTable(cP, cQ, r2)


if __name__ == "__main__":
    import os
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"), exist_ok=True)
    import sys, profiles, json
    fd = sys.argv[1]
    rng = np.random.default_rng(0)
    days = list(rng.choice(profiles.TRAIN_DAYS, 60, replace=False))
    tab = build(fd, days, profiles.test_scenarios()[::4])
    tab.save(f"runs/sens_table_{fd}.pkl")
    print(json.dumps(tab.r2, indent=1))
