# -*- coding: utf-8 -*-
"""Slope-case ablation/comparison + lambda sensitivity + full-23 GWO-N/GWO-DE."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(os.path.dirname(ROOT), "第6章_敏感性分析", "代码"))
sys.path.insert(0, os.path.dirname(ROOT))
import slope_utils as su
from run_experiments_v2 import GWO, GWO_N, GWO_DE, IGWO, CGWO, SMA, HHO
from run_experiments import FN, BOUNDS, _bounds

H, A, G, C, P = 10.0, 45.0, 20.0, 20.0, 20.0
L = su.slope_extent(H, A)
LB = np.array([-0.8 * H, -2.0 * H, 0.4 * H])
UB = np.array([L + 1.5 * H, 2.5 * H, 3.5 * H])


def slope_fobj(lam=None):
    def base(x):
        fv = su.bishop_fs(H, A, G, C, P, x[0], x[1], x[2], n_slices=40)
        if fv is None:
            fv = su.bishop_fs(H, A, G, C, P, x[0], x[1], x[2], n_slices=40, mode="upper")
        return fv
    if lam is None:
        return lambda x: su.bishop_fs_masked(x, H, A, G, C, P, n_slices=40)
    return lambda x: (lam if (base(x) is None or not np.isfinite(base(x))) else base(x))


def slope_bench(alg_fn, lam=None, runs=30, N=30, T=100):
    fobj = slope_fobj(lam)
    bests = np.zeros(runs)
    convs = np.zeros(runs)
    for r in range(runs):
        best, pos, curve = alg_fn(fobj, LB, UB, 3, N=N, T=T, seed=20000 + r)
        bests[r] = best
        c = np.where(curve <= best * 1.001)[0]
        convs[r] = c[0] + 1 if len(c) else T
    return {
        "mean": float(bests.mean()), "std": float(bests.std(ddof=1)),
        "best": float(bests.min()), "mean_conv": float(convs.mean()),
    }


def main():
    out = {}
    # 1) slope-case ablation (GWO / GWO-N / GWO-DE / IGWO)
    print("== slope ablation ==", flush=True)
    out["slope_ablation"] = {}
    for name, fnc in [("GWO", GWO), ("GWO_N", GWO_N), ("GWO_DE", GWO_DE), ("IGWO", IGWO)]:
        out["slope_ablation"][name] = slope_bench(fnc)
        print("  ", name, out["slope_ablation"][name], flush=True)

    # 2) slope-case extended comparison (CGWO / SMA / HHO)
    print("== slope comparison ==", flush=True)
    out["slope_comparison"] = {}
    for name, fnc in [("CGWO", CGWO), ("SMA", SMA), ("HHO", HHO)]:
        out["slope_comparison"][name] = slope_bench(fnc)
        print("  ", name, out["slope_comparison"][name], flush=True)

    # 3) lambda sensitivity (IGWO with lam = 100 / 1000 / 10000)
    print("== lambda sensitivity ==", flush=True)
    out["lambda_sens"] = {}
    for lam in [100.0, 1000.0, 10000.0]:
        out["lambda_sens"][str(int(lam))] = slope_bench(IGWO, lam=lam, runs=20)
        print("  lam=", lam, out["lambda_sens"][str(int(lam))], flush=True)

    # 4) full-23 GWO-N / GWO-DE (30 runs) for the full ablation table
    print("== full 23 GWO-N / GWO-DE ==", flush=True)
    funcs = [f"F{i}" for i in range(1, 24)]
    out["GWO_N"] = {}
    out["GWO_DE"] = {}
    for fn in funcs:
        lb, ub = _bounds(fn)
        dim = BOUNDS[fn][2]
        fobj = FN[fn]
        for name, fnc in [("GWO_N", GWO_N), ("GWO_DE", GWO_DE)]:
            b = np.zeros(30)
            for r in range(30):
                best, _, _ = fnc(fobj, lb, ub, dim, N=30, T=500, seed=1000 + r)
                b[r] = best
            out[name][fn] = {"mean": float(b.mean()), "std": float(b.std(ddof=1)),
                             "best": float(b.min())}
        print(f"  {fn} GWO_N={out['GWO_N'][fn]['mean']:.4e} GWO_DE={out['GWO_DE'][fn]['mean']:.4e}", flush=True)

    with open(os.path.join(ROOT, "slope_and_full_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE -> slope_and_full_results.json", flush=True)


if __name__ == "__main__":
    main()
