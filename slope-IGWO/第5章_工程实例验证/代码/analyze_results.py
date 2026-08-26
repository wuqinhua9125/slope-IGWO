import sys
import os
import numpy as np
from scipy.io import loadmat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
res = loadmat(os.path.join(ROOT, "数据", "ch5_results.mat"))
refs = loadmat(os.path.join(ROOT, "数据", "refs.mat"))

refF = refs["refF"].ravel()
curves = res["curves"]          # (ncase, 3) cell
convM = res["convM"]
Fmean = res["Fmean"]
Fstd = res["Fstd"]
Fbest = res["Fbest"]
algos = ["GWO", "IGWO", "PSO"]

print("Case | algo | best | mean | std | ref | mean_err% | std_rel")
for k in range(5):
    for a in range(3):
        err = (Fmean[k, a] - refF[k]) / refF[k] * 100
        print(f"{k+1} | {algos[a]:4s} | {Fbest[k,a]:.5f} | {Fmean[k,a]:.5f} | "
              f"{Fstd[k,a]:.5f} | {refF[k]:.5f} | {err:+.3f}% | {Fstd[k,a]/refF[k]*100:.3f}%")

def get_curve(k, a):
    c = curves[k, a]
    arr = np.asarray(c)
    if arr.dtype == object:
        arr = np.asarray(arr[0], dtype=float)
    return arr

# iterations to reach ref +/- 0.5% and +/- 0.2% (per run, from best-so-far curves)
for tol in (0.005, 0.002):
    print(f"\nIterations to reach ref±{tol*100:.1f}% (mean over 30 runs):")
    for k in range(5):
        row = []
        for a in range(3):
            c = get_curve(k, a)          # (T, 30)
            thr = (1 + tol) * refF[k]
            it = np.argmax(c <= thr, axis=0)
            it = np.where(c[-1, :] <= thr, it + 1, 100)
            row.append(it.mean())
        print(f"case {k+1}: GWO={row[0]:.1f} IGWO={row[1]:.1f} PSO={row[2]:.1f}")

# mean curves: how fast does each reach 0.3% above ref (case 1)
print("\nMean curves around ref+0.3% (case 1, iterations 1..50):")
c1 = get_curve(0, 0).mean(axis=1)
c1i = get_curve(0, 1).mean(axis=1)
c1p = get_curve(0, 2).mean(axis=1)
for t in [1, 3, 5, 10, 15, 20, 30, 40, 50]:
    print(f"  t={t:2d}: GWO={c1[t-1]:.4f} IGWO={c1i[t-1]:.4f} PSO={c1p[t-1]:.4f}")
