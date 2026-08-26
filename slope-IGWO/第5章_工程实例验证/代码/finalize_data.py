"""Consolidate Chapter 5 computation results into final_data.json."""
import json
import math
import os
import numpy as np
from scipy.io import loadmat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = loadmat(os.path.join(ROOT, "数据", "ch5_results.mat"))
refs = loadmat(os.path.join(ROOT, "数据", "refs.mat"))

refF = refs["refF"].ravel()
refX = refs["refX"]
algos = ["GWO", "IGWO", "PSO"]

CASES = [
    {"no": 1, "src": "Cheng et al. (2007)", "ref_lit": 0.74,
     "H": 6.0, "beta": 45.0, "gam": 20.0, "c": 2.0, "phi": 25.0,
     "note": "均质土坡（c=2 kPa, φ=25°）"},
    {"no": 2, "src": "Cheng et al. (2007)", "ref_lit": 0.98,
     "H": 6.0, "beta": 45.0, "gam": 20.0, "c": 5.0, "phi": 25.0,
     "note": "均质土坡（c=5 kPa, φ=25°）"},
    {"no": 3, "src": "Cheng et al. (2007)", "ref_lit": 1.28,
     "H": 6.0, "beta": 45.0, "gam": 20.0, "c": 5.0, "phi": 35.0,
     "note": "均质土坡（c=5 kPa, φ=35°）"},
    {"no": 4, "src": "Cheng et al. (2007)", "ref_lit": 1.63,
     "H": 6.0, "beta": 45.0, "gam": 20.0, "c": 10.0, "phi": 35.0,
     "note": "均质土坡（c=10 kPa, φ=35°）"},
    {"no": 5, "src": "依托工程（公路路堑边坡）", "ref_lit": None,
     "H": 14.0, "beta": 38.66, "gam": 19.0, "c": 17.0, "phi": 22.0,
     "note": "国内某高速公路典型路堑边坡"},
]

def get_curve(k, a):
    c = res["curves"][k, a]
    arr = np.asarray(c)
    if arr.dtype == object:
        arr = np.asarray(arr[0], dtype=float)
    return arr

def slope_profile(cse, n=200):
    H, beta = cse["H"], cse["beta"]
    L = H / math.tan(math.radians(beta))
    xs = np.linspace(-0.6 * H, L + 0.5 * H, n)
    ys = np.where(xs < 0, 0.0, np.where(xs <= L, xs * math.tan(math.radians(beta)), H))
    return xs, ys

def circle_intersections(cx, cy, R, cse, ns=4000):
    H, beta = cse["H"], cse["beta"]
    L = H / math.tan(math.radians(beta))
    def yg(x):
        if x < 0: return 0.0
        if x <= L: return x * math.tan(math.radians(beta))
        return H
    def g(x):
        return (x - cx)**2 + (yg(x) - cy)**2 - R**2
    xs = np.linspace(cx - R, cx + R, ns)
    gv = np.array([g(x) for x in xs])
    roots = []
    for i in range(len(xs) - 1):
        if gv[i] == 0:
            roots.append(xs[i])
        elif gv[i] * gv[i+1] < 0:
            a, b = xs[i], xs[i+1]
            for _ in range(60):
                m = (a + b) / 2
                if g(a) * g(m) <= 0: b = m
                else: a = m
            roots.append((a + b) / 2)
    return sorted(roots)

def arc_points(cx, cy, R, cse, n=150):
    roots = circle_intersections(cx, cy, R, cse)
    if len(roots) < 2:
        return None
    x1, x2 = roots[0], roots[-1]
    xs = np.linspace(x1, x2, n)
    ys = cy - np.sqrt(np.maximum(R**2 - (xs - cx)**2, 0))
    return xs, ys

data = {"cases": [], "summary": {}}
Ffine = res["Ffine"]
Xbest = res["Xbest"]
Fmean = res["Fmean"]
Fstd = res["Fstd"]
convM = res["convM"]
timeM = res["timeM"]

for k in range(5):
    cse = CASES[k]
    ref = float(refF[k])
    row = {
        "no": k + 1,
        "src": cse["src"],
        "ref_lit": cse["ref_lit"],
        "H": cse["H"], "beta": cse["beta"], "gam": cse["gam"],
        "c": cse["c"], "phi": cse["phi"],
        "note": cse["note"],
        "ref_F": round(ref, 6),
        "ref_circle": [round(float(x), 4) for x in refX[k]],
        "ref_diff_lit_pct": None if cse["ref_lit"] is None
            else round((ref - cse["ref_lit"]) / cse["ref_lit"] * 100, 3),
        "algo": {}
    }
    prof = slope_profile(cse)
    row["profile"] = [[round(float(x), 3), round(float(y), 3)] for x, y in zip(*prof)]
    for a in range(3):
        nm = algos[a]
        c = get_curve(k, a)
        thr = 1.005 * ref
        it = np.argmax(c <= thr, axis=0)
        it = np.where(c[-1, :] <= thr, it + 1, 100)
        thr2 = 1.002 * ref
        it2 = np.argmax(c <= thr2, axis=0)
        it2 = np.where(c[-1, :] <= thr2, it2 + 1, 100)
        bestf = float(Ffine[k, a])
        row["algo"][nm] = {
            "best": round(bestf, 6),
            "best_err_pct": round((bestf - ref) / ref * 100, 3),
            "mean": round(float(Fmean[k, a]), 6),
            "mean_err_pct": round((float(Fmean[k, a]) - ref) / ref * 100, 3),
            "std": round(float(Fstd[k, a]), 6),
            "std_pct": round(float(Fstd[k, a]) / ref * 100, 3),
            "conv05": round(float(it.mean()), 1),
            "conv02": round(float(it2.mean()), 1),
            "time_s": round(float(timeM[k, a]), 2),
            "circle": [round(float(x), 4) for x in Xbest[k, a]],
        }
        arc = arc_points(Xbest[k, a, 0], Xbest[k, a, 1], Xbest[k, a, 2], cse)
        if arc is not None:
            row["algo"][nm]["arc"] = [[round(float(x), 3), round(float(y), 3)]
                                      for x, y in zip(*arc)]
    arc = arc_points(refX[k, 0], refX[k, 1], refX[k, 2], cse)
    if arc is not None:
        row["ref_arc"] = [[round(float(x), 3), round(float(y), 3)]
                          for x, y in zip(*arc)]
    data["cases"].append(row)

with open(os.path.join(ROOT, "数据", "final_data.json"), "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)

print("saved final_data.json")
for k in range(5):
    r = data["cases"][k]
    print(f"case {k+1}: ref={r['ref_F']} lit={r['ref_lit']} "
          f"diff={r['ref_diff_lit_pct']}")
    for nm in algos:
        a = r["algo"][nm]
        print(f"  {nm}: best={a['best']} ({a['best_err_pct']:+.3f}%) "
              f"mean={a['mean']} ({a['mean_err_pct']:+.3f}%) std={a['std']} "
              f"conv05={a['conv05']} conv02={a['conv02']} t={a['time_s']}s")
