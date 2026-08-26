# -*- coding: utf-8 -*-
"""GWO / IGWO on the 9 functions missing from results_30runs.json (30 runs)."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from run_experiments_v2 import GWO, IGWO
from run_experiments import FN, BOUNDS, _bounds

MISSING = ["F4", "F6", "F14", "F16", "F17", "F18", "F19", "F20", "F22"]


def main():
    out = {"GWO": {}, "IGWO": {}}
    for name, fnc in [("GWO", GWO), ("IGWO", IGWO)]:
        for fn in MISSING:
            lb, ub = _bounds(fn)
            dim = BOUNDS[fn][2]
            fobj = FN[fn]
            b = np.zeros(30)
            for r in range(30):
                best, _, _ = fnc(fobj, lb, ub, dim, N=30, T=500, seed=1000 + r)
                b[r] = best
            out[name][fn] = {"mean": float(b.mean()), "std": float(b.std(ddof=1)),
                             "best": float(b.min())}
            print(f"  {name} {fn}: mean={b.mean():.4e}", flush=True)
    with open(os.path.join(ROOT, "missing_gwo.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE -> missing_gwo.json", flush=True)


if __name__ == "__main__":
    main()
