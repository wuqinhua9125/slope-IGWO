# -*- coding: utf-8 -*-
"""
Corrected / coherent benchmark suite.
  * GWO-family replicates the MATLAB GWO.m / IGWO.m leader update exactly
    (running-best, non-cascade) so absolute numbers line up with the paper.
  * CGWO uses Tent-map chaotic initialization (uniform spread) + standard GWO.
  * Fast reliability (reduced sample size) + layered slope example.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_experiments import (FN, BOUNDS, _bounds, SMA, HHO, layered_bishop,
                             grid_search_layered, norm_cdf, norm_ppf)


def _gwo_mirjalili(fobj, lb, ub, dim, N, T, seed, nonlinear, de,
                   F=0.5, CR=0.9, tent_init=False):
    rng = np.random.default_rng(seed)
    alpha_pos = np.zeros(dim)
    alpha_score = np.inf
    beta_pos = np.zeros(dim)
    beta_score = np.inf
    delta_pos = np.zeros(dim)
    delta_score = np.inf
    if tent_init:
        y = rng.random(dim)
        pos = np.zeros((N, dim))
        for i in range(N):
            y = np.where(y < 0.7, y / 0.7, (1.0 - y) / 0.3)
            pos[i] = y
        pos = lb + pos * (ub - lb)
    else:
        pos = rng.random((N, dim)) * (ub - lb) + lb
    curve = np.zeros(T)
    l = 0
    while l < T:
        # leader update (exact MATLAB non-cascade rule)
        for i in range(N):
            pos[i] = np.clip(pos[i], lb, ub)
            f = fobj(pos[i])
            if f < alpha_score:
                alpha_score = f
                alpha_pos = pos[i].copy()
            if f > alpha_score and f < beta_score:
                beta_score = f
                beta_pos = pos[i].copy()
            if f > alpha_score and f > beta_score and f < delta_score:
                delta_score = f
                delta_pos = pos[i].copy()
        a = 2 - 2 * (l / T) ** 1.5 if nonlinear else 2 - 2 * (l / T)
        r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A1 = 2 * a * r1 - a; C1 = 2 * r2
        X1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - pos)
        r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A2 = 2 * a * r1 - a; C2 = 2 * r2
        X2 = beta_pos - A2 * np.abs(C2 * beta_pos - pos)
        r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A3 = 2 * a * r1 - a; C3 = 2 * r2
        X3 = delta_pos - A3 * np.abs(C3 * delta_pos - pos)
        pos = (X1 + X2 + X3) / 3
        if de and l >= T / 2:
            for i in range(N):
                rp = rng.choice(N, 3, replace=False)
                v = np.clip(pos[rp[0]] + F * (pos[rp[1]] - pos[rp[2]]), lb, ub)
                jr = rng.integers(dim)
                mask = rng.random(dim) <= CR
                mask[jr] = True
                u = np.where(mask, v, pos[i])
                fu = fobj(u)
                if fu < fobj(pos[i]):
                    pos[i] = u
                    if fu < alpha_score:
                        alpha_score = fu
                        alpha_pos = u.copy()
                    elif fu > alpha_score and fu < beta_score:
                        beta_score = fu
                        beta_pos = u.copy()
                    elif fu > alpha_score and fu > beta_score and fu < delta_score:
                        delta_score = fu
                        delta_pos = u.copy()
        l += 1
        curve[l - 1] = alpha_score
    return float(alpha_score), alpha_pos.copy(), curve


def GWO(f, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_mirjalili(f, lb, ub, dim, N, T, seed, False, False)


def GWO_N(f, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_mirjalili(f, lb, ub, dim, N, T, seed, True, False)


def GWO_DE(f, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_mirjalili(f, lb, ub, dim, N, T, seed, False, True)


def IGWO(f, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_mirjalili(f, lb, ub, dim, N, T, seed, True, True)


def CGWO(f, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_mirjalili(f, lb, ub, dim, N, T, seed, False, False, tent_init=True)


def bench(algos, funcs, runs=15, N=30, T=500):
    out = {}
    for a in algos:
        out[a] = {}
        for fn in funcs:
            lb, ub = _bounds(fn)
            dim = BOUNDS[fn][2]
            fobj = FN[fn]
            bests = np.zeros(runs)
            for r in range(runs):
                best, _, _ = ALGO[a](fobj, lb, ub, dim, N=N, T=T, seed=1000 + r)
                bests[r] = best
            out[a][fn] = {"min": float(bests.min()), "mean": float(bests.mean()),
                          "std": float(bests.std(ddof=1))}
            print(f"  {a} {fn}: mean={bests.mean():.4e} std={bests.std(ddof=1):.4e}", flush=True)
    return out


ALGO = {"GWO": GWO, "GWO_N": GWO_N, "GWO_DE": GWO_DE, "IGWO": IGWO,
        "CGWO": CGWO, "SMA": SMA, "HHO": HHO}


def main():
    funcs12 = ["F1", "F2", "F3", "F5", "F7", "F9", "F10", "F11", "F12", "F13", "F21", "F23"]
    funcs23 = [f"F{i}" for i in range(1, 24)]
    runs = 15
    print("== Ablation (running-best, coherent) on 23 functions ==", flush=True)
    abl = bench(["GWO", "GWO_N", "GWO_DE", "IGWO"], funcs23, runs=runs)
    print("== Expanded comparison (CGWO / SMA / HHO) on 12 functions ==", flush=True)
    cmp = bench(["CGWO", "SMA", "HHO"], funcs12, runs=runs)

    print("== Reliability (Monte Carlo, reduced n) ==", flush=True)
    sys.path.append(os.path.join(os.path.dirname(ROOT), "第6章_敏感性分析", "代码"))
    import slope_utils as su
    H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0
    (cx0, cy0, R0), Fs0 = su.optimize_slope(H0, A0, G0, C0, P0)
    n_mc, n_marg = 30000, 20000
    rng = np.random.default_rng(7)
    cov_c, cov_phi, cov_g = 0.30, 0.15, 0.05
    sig_ln = math.sqrt(math.log(1 + cov_c ** 2))
    mu_ln = math.log(C0) - 0.5 * sig_ln ** 2
    c_s = rng.lognormal(mu_ln, sig_ln, n_mc)
    phi_s = rng.normal(P0, P0 * cov_phi, n_mc)
    g_s = rng.normal(G0, G0 * cov_g, n_mc)
    Fs = np.empty(n_mc)
    for i in range(n_mc):
        Fs[i] = su.bishop_fs(H0, A0, g_s[i], c_s[i], phi_s[i], cx0, cy0, R0, n_slices=40)
    Fs = Fs[~np.isnan(Fs)]
    Pf = float(np.mean(Fs < 1.0))
    rel = {
        "Fs0": float(Fs0), "circle": [float(cx0), float(cy0), float(R0)],
        "n_mc": int(len(Fs)), "Pf": Pf, "beta": -norm_ppf(Pf),
        "mean_Fs": float(np.mean(Fs)), "std_Fs": float(np.std(Fs)),
        "cov_Fs": float(np.std(Fs) / np.mean(Fs)),
    }
    marg = {}
    for name, arr, n in [("c", c_s, n_marg), ("phi", phi_s, n_marg), ("gamma", g_s, n_marg)]:
        Fm = np.empty(n)
        for i in range(n):
            cc = arr[i] if name == "c" else C0
            pp = arr[i] if name == "phi" else P0
            gg = arr[i] if name == "gamma" else G0
            Fm[i] = su.bishop_fs(H0, A0, gg, cc, pp, cx0, cy0, R0, n_slices=40)
        Fm = Fm[~np.isnan(Fm)]
        pf = float(np.mean(Fm < 1.0))
        marg[name] = {"Pf": pf, "beta": -norm_ppf(pf), "std_Fs": float(np.std(Fm))}
    rel["marginal"] = marg
    print("  reliability:", json.dumps(rel, ensure_ascii=False), flush=True)

    print("== Layered slope ==", flush=True)
    strong = [{"bottom": -100.0, "top": 100.0, "c": 25.0, "phi": 28.0, "gamma": 20.0}]
    layered = [
        {"bottom": 4.0, "top": 100.0, "c": 25.0, "phi": 28.0, "gamma": 20.0},
        {"bottom": 2.0, "top": 4.0, "c": 5.0, "phi": 10.0, "gamma": 18.0},
        {"bottom": -100.0, "top": 2.0, "c": 15.0, "phi": 20.0, "gamma": 19.0},
    ]
    f_hom, c_hom = grid_search_layered(10.0, 45.0, strong, n=30)
    f_lay, c_lay = grid_search_layered(10.0, 45.0, layered, n=30)
    lyr = {"homogeneous_strong": {"Fs": f_hom, "circle": c_hom},
           "weak_interlayer": {"Fs": f_lay, "circle": c_lay}}
    print("  layered:", json.dumps(lyr, ensure_ascii=False), flush=True)

    out = {"ablation": abl, "comparison": cmp, "reliability": rel, "layered": lyr,
           "settings": {"runs": runs, "N": 30, "T": 500}}
    with open(os.path.join(ROOT, "revision_results_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE -> revision_results_v2.json", flush=True)


if __name__ == "__main__":
    main()
