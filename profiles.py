"""
profiles.py -- daily load and PV availability profiles (48 x 30-min steps).

Load: measured-feeder-derived hourly per-phase load shapes of the EPRI Ckt24
test circuit (LS_PhaseA/B/C.txt, 8760 h, distributed with OpenDSS),
normalised to an annual peak of 1.0 and linearly interpolated to 30 min.
Each bus/phase load of a feeder is multiplied by the shape of its phase, so
the per-phase load is unbalanced in time as well as in magnitude.

PV: a clear-sky envelope (solar geometry at 35 deg N for the day of year)
multiplied by a stochastic clearness process (daily clearness index drawn
from a Beta distribution, intra-day AR(1) cloud fluctuations), seeded by the
day index so every day is reproducible.  Three measured one-day PV profiles
distributed with OpenDSS (pclear.csv, pcloud.csv, LoadshapePV2.csv, 1-s
resolution) are additionally used as held-out test days only.

Split: TEST iff d % 10 == 3 (37 days), VALIDATION iff d % 10 == 7 (36 days,
used only for hyper-parameter selection), otherwise TRAIN (292 days).
"""
from __future__ import annotations
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
T = 48           # steps per day
DT_H = 0.5       # hours per step
LAT = np.deg2rad(35.0)

_cache: dict = {}


def _load_shapes():
    if "load" not in _cache:
        sh = []
        for ph in "ABC":
            x = np.loadtxt(os.path.join(DATA, f"LS_Phase{ph}.txt"))
            x = np.concatenate([x, x[-1:]])[:8761]
            if len(x) < 8761:
                x = np.concatenate([x, np.repeat(x[-1], 8761 - len(x))])
            sh.append(x / x.max())
        _cache["load"] = np.stack(sh)          # (3, 8761)
    return _cache["load"]


def load_profile(day: int) -> np.ndarray:
    """(T+1, 3) per-phase load multiplier for `day` (0..364)."""
    sh = _load_shapes()
    h = day * 24 + np.arange(T + 1) * DT_H
    out = np.stack([np.interp(h, np.arange(sh.shape[1]), sh[p]) for p in range(3)], 1)
    return out


def clear_sky(day: int) -> np.ndarray:
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + day + 1) / 365)
    hours = np.arange(T + 1) * DT_H            # mid-interval solar time
    ha = np.deg2rad(15 * (hours - 12))
    cosz = np.sin(LAT) * np.sin(decl) + np.cos(LAT) * np.cos(decl) * np.cos(ha)
    cosz = np.clip(cosz, 0, None)
    return cosz ** 1.15 / (np.cos(LAT - np.deg2rad(23.45)) ** 1.15)  # 1.0 ~ summer-noon peak


def pv_profile(day: int) -> np.ndarray:
    """(T+1,) PV availability as a fraction of inverter rating, in [0, 1]."""
    if day < 0:                       # measured held-out PV days: -1, -2, -3
        return measured_pv(-day - 1)
    rng = np.random.default_rng(10_000 + day)
    k_day = rng.beta(5.0, 1.8)                         # daily clearness (mean ~0.74)
    e = np.zeros(T + 1)
    sig = 0.25 * (1 - k_day) + 0.03
    for t in range(1, T + 1):
        e[t] = 0.7 * e[t - 1] + rng.normal(0, sig)
    k = np.clip(k_day + e, 0.05, 1.0)
    return np.clip(clear_sky(day) * k, 0, 1)


def measured_pv(i: int) -> np.ndarray:
    files = ["pclear.csv", "pcloud.csv", "LoadshapePV2.csv"]
    key = ("mpv", i)
    if key not in _cache:
        x = np.loadtxt(os.path.join(DATA, files[i]), delimiter=",", usecols=0)
        n = len(x)
        x = x[: (n // T) * T].reshape(T, -1).mean(1)   # 30-min averages
        x = np.concatenate([x, x[:1]])
        ref = np.loadtxt(os.path.join(DATA, "pclear.csv"), delimiter=",", usecols=0)
        ref = ref[: (len(ref) // T) * T].reshape(T, -1).mean(1).max()
        _cache[key] = np.clip(x / max(ref, x.max()), 0, 1)
    return _cache[key]


# ---------------------------------------------------------------- split
TEST_DAYS = [d for d in range(365) if d % 10 == 3]
VAL_DAYS = [d for d in range(365) if d % 10 == 7]          # hyper-parameter selection only
TRAIN_DAYS = [d for d in range(365) if d % 10 not in (3, 7)]
# measured-PV held-out days: (load day, pv id) pairs, encoded as pv day -1..-3
MEASURED_TEST = [(TEST_DAYS[5], -1), (TEST_DAYS[18], -2), (TEST_DAYS[30], -3)]


def test_scenarios():
    """List of (load_day, pv_day) held-out scenarios (37 + 3 = 40)."""
    return [(d, d) for d in TEST_DAYS] + MEASURED_TEST


def day_stats(load_day, pv_day):
    lp = load_profile(load_day).mean(1)
    pv = pv_profile(pv_day)
    return dict(peak_load=float(lp.max()), min_load=float(lp.min()),
                pv_energy=float(pv.sum() * DT_H),
                pv_over_load_noon=float(pv[20:32].mean() / lp[20:32].mean()))


def val_scenarios():
    return [(d, d) for d in VAL_DAYS]
