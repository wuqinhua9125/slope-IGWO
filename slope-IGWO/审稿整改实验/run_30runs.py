# -*- coding: utf-8 -*-
"""Re-run ablation + comparison at 30 independent runs (to match the paper)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_experiments_v2 import GWO, GWO_N, GWO_DE, IGWO, CGWO, SMA, HHO
from run_experiments import FN, BOUNDS, _bounds

FUNC_ABL = ["F1", "F2", "F3", "F5", "F7", "F8", "F9", "F10", "F11", "F13", "F15", "F21"]
FUNC_CMP = ["F1", "F2", "F3", "F5", "F7", "F9", "F10", "F11", "F12", "F13", "F21", "F23"]
FUNC_UNION = sorted(set(FUNC_ABL) | set(FUNC_CMP),
                    key=lambda f: int(f[1:]))


def bench(algo_fn, funcs, runs=30, N=30, T=500):
    out = {}
    for fn in funcs:
        lb, ub = _bounds(fn)
        dim = BOUNDS[fn][2]
        fobj = FN[fn]
        bests = np.zeros(runs)
        for r in range(runs):
            best, _, _ = algo_fn(fobj, lb, ub, dim, N=N, T=T, seed=1000 + r)
            bests[r] = best
        out[fn] = {"min": float(bests.min()), "mean": float(bests.mean()),
                   "std": float(bests.std(ddof=1))}
        print(f"  {algo_fn.__name__} {fn}: mean={bests.mean():.4e}", flush=True)
    return out


def main():
    data = {}
    for name, fnc, funcs in [
        ("GWO", GWO, FUNC_UNION),
        ("IGWO", IGWO, FUNC_UNION),
        ("GWO_N", GWO_N, FUNC_ABL),
        ("GWO_DE", GWO_DE, FUNC_ABL),
        ("CGWO", CGWO, FUNC_CMP),
        ("SMA", SMA, FUNC_CMP),
        ("HHO", HHO, FUNC_CMP),
    ]:
        print(f"== {name} ==", flush=True)
        data[name] = bench(fnc, funcs, runs=30)
    with open(os.path.join(ROOT, "results_30runs.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("DONE -> results_30runs.json", flush=True)


if __name__ == "__main__":
    main()
