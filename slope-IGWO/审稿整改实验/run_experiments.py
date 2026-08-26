# -*- coding: utf-8 -*-
"""
Supplementary experiments to address the 7 review comments.
  (2) Ablation: GWO / GWO-N / GWO-DE / IGWO on benchmark functions
  (4) Expanded comparison: CGWO / SMA / HHO vs GWO / IGWO
  (7) Reliability: Monte Carlo on the baseline slope
  (3) Layered / weak-interlayer slope: layered Bishop + critical slip search
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- benchmark
def _u(x, a, k, m):
    return k * ((x - a) ** m) * (x > a) + k * ((-x - a) ** m) * (x < (-a))


def F1(x):
    return float(np.sum(x ** 2))


def F2(x):
    return float(np.sum(np.abs(x)) + np.prod(np.abs(x)))


def F3(x):
    return float(np.sum(np.cumsum(x) ** 2))


def F4(x):
    return float(np.max(np.abs(x)))


def F5(x):
    d = x.size
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2))


def F6(x):
    return float(np.sum((x + 0.5) ** 2))


def F7(x):
    d = x.size
    return float(np.sum(np.arange(1, d + 1) * (x ** 4)) + np.random.rand())


def F8(x):
    return float(np.sum(-x * np.sin(np.sqrt(np.abs(x)))))


def F9(x):
    d = x.size
    return float(np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)) + 10 * d)


def F10(x):
    d = x.size
    return float(-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / d))
                 - np.exp(np.sum(np.cos(2 * np.pi * x)) / d) + 20 + np.e)


def F11(x):
    d = x.size
    return float(np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(np.arange(1, d + 1)))) + 1)


def F12(x):
    d = x.size
    o = (np.pi / d) * (10 * (np.sin(np.pi * (1 + (x[0] + 1) / 4)) ** 2)
                       + np.sum((x[:-1] + 1) ** 2 * (1 + 10 * (np.sin(np.pi * (1 + (x[1:] + 1) / 4))) ** 2))
                       + ((x[-1] + 1) / 4) ** 2) + np.sum(_u(x, 10, 100, 4))
    return float(o)


def F13(x):
    d = x.size
    o = 0.1 * ((np.sin(3 * np.pi * x[0])) ** 2
               + np.sum((x[:-1] - 1) ** 2 * (1 + (np.sin(3 * np.pi * x[1:])) ** 2))
               + ((x[-1] - 1) ** 2) * (1 + (np.sin(2 * np.pi * x[-1])) ** 2)) + np.sum(_u(x, 5, 100, 4))
    return float(o)


def F14(x):
    aS = np.array([-32, -16, 0, 16, 32] * 5)
    bS = np.array([[-32] * 5 + [-16] * 5 + [0] * 5 + [16] * 5 + [32] * 5])
    aS = np.vstack([aS, bS])
    b = np.sum((x[:, None] - aS) ** 6, axis=0)
    return float((1 / 500 + np.sum(1 / (np.arange(1, 26) + b))) ** -1)


def F15(x):
    aK = np.array([.1957, .1947, .1735, .16, .0844, .0627, .0456, .0342, .0323, .0235, .0246])
    bK = 1 / np.array([.25, .5, 1, 2, 4, 6, 8, 10, 12, 14, 16])
    return float(np.sum((aK - (x[0] * (bK ** 2 + x[1] * bK)) / (bK ** 2 + x[2] * bK + x[3])) ** 2))


def F16(x):
    return float(4 * x[0] ** 2 - 2.1 * x[0] ** 4 + x[0] ** 6 / 3 + x[0] * x[1] - 4 * x[1] ** 2 + 4 * x[1] ** 4)


def F17(x):
    return float((x[1] - 5.1 * x[0] ** 2 / (4 * np.pi ** 2) + 5 / np.pi * x[0] - 6) ** 2
                 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x[0]) + 10)


def F18(x):
    return float((1 + (x[0] + x[1] + 1) ** 2 * (19 - 14 * x[0] + 3 * x[0] ** 2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1] ** 2))
                 * (30 + (2 * x[0] - 3 * x[1]) ** 2 * (18 - 32 * x[0] + 12 * x[0] ** 2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1] ** 2)))


def F19(x):
    aH = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]])
    cH = np.array([1, 1.2, 3, 3.2])
    pH = np.array([[.3689, .117, .2673], [.4699, .4387, .747], [.1091, .8732, .5547], [.03815, .5743, .8828]])
    o = 0.0
    for i in range(4):
        o -= cH[i] * np.exp(-np.sum(aH[i] * (x - pH[i]) ** 2))
    return float(o)


def F20(x):
    aH = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14],
                   [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]])
    cH = np.array([1, 1.2, 3, 3.2])
    pH = np.array([[.1312, .1696, .5569, .0124, .8283, .5886],
                   [.2329, .4135, .8307, .3736, .1004, .9991],
                   [.2348, .1415, .3522, .2883, .3047, .6650],
                   [.4047, .8828, .8732, .5743, .1091, .0381]])
    o = 0.0
    for i in range(4):
        o -= cH[i] * np.exp(-np.sum(aH[i] * (x - pH[i]) ** 2))
    return float(o)


_aSH = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
                 [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]])
_cSH = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])


def _shekel(x, m):
    o = 0.0
    for i in range(m):
        o -= 1 / (np.sum((x - _aSH[i]) ** 2) + _cSH[i])
    return float(o)


def F21(x):
    return _shekel(x, 5)


def F22(x):
    return _shekel(x, 7)


def F23(x):
    return _shekel(x, 10)


BOUNDS = {
    "F1": (-100, 100, 30), "F2": (-10, 10, 30), "F3": (-100, 100, 30),
    "F4": (-100, 100, 30), "F5": (-30, 30, 30), "F6": (-100, 100, 30),
    "F7": (-1.28, 1.28, 30), "F8": (-500, 500, 30), "F9": (-5.12, 5.12, 30),
    "F10": (-32, 32, 30), "F11": (-600, 600, 30), "F12": (-50, 50, 30),
    "F13": (-50, 50, 30), "F14": (-65.536, 65.536, 2), "F15": (-5, 5, 4),
    "F16": (-5, 5, 2), "F17": (-5, 10, 2), "F18": (-2, 2, 2),
    "F19": (0, 1, 3), "F20": (0, 1, 6), "F21": (0, 10, 4),
    "F22": (0, 10, 4), "F23": (0, 10, 4),
}
FN = {f"F{i}": globals()[f"F{i}"] for i in range(1, 24)}


def _bounds(func):
    lb, ub, dim = BOUNDS[func]
    lb = np.array([-5, 0]) if func == "F17" else np.full(dim, lb)
    ub = np.array([10, 15]) if func == "F17" else np.full(dim, ub)
    return lb, ub


# ---------------------------------------------------------------- algorithms
def _gwo_core(fobj, lb, ub, dim, N, T, seed, nonlinear, de, F=0.5, CR=0.9,
              chaos=False):
    rng = np.random.default_rng(seed)
    if chaos:
        y = rng.random(dim)
        pos = np.zeros((N, dim))
        for i in range(N):
            y = 4.0 * y * (1.0 - y)
            pos[i] = y
        pos = lb + pos * (ub - lb)
    else:
        pos = rng.random((N, dim)) * (ub - lb) + lb
    fit = np.array([fobj(p) for p in pos])
    curve = np.zeros(T)
    for t in range(1, T + 1):
        order = np.argsort(fit)
        alpha, beta, delta = pos[order[0]], pos[order[1]], pos[order[2]]
        a = 2 - 2 * (t / T) ** 1.5 if nonlinear else 2 - 2 * (t / T)
        if chaos:
            r1 = np.zeros((N, dim)); r2 = np.zeros((N, dim))
            y1 = rng.random((N, dim)); y2 = rng.random((N, dim))
            r1 = 4 * y1 * (1 - y1)
            r2 = 4 * y2 * (1 - y2)
        else:
            r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A1 = 2 * a * r1 - a; C1 = 2 * r2
        X1 = alpha - A1 * np.abs(C1 * alpha - pos)
        r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A2 = 2 * a * r1 - a; C2 = 2 * r2
        X2 = beta - A2 * np.abs(C2 * beta - pos)
        r1 = rng.random((N, dim)); r2 = rng.random((N, dim))
        A3 = 2 * a * r1 - a; C3 = 2 * r2
        X3 = delta - A3 * np.abs(C3 * delta - pos)
        new_pos = np.clip((X1 + X2 + X3) / 3, lb, ub)
        new_fit = np.array([fobj(p) for p in new_pos])
        if de and t >= T / 2:
            for i in range(N):
                rp = rng.choice(N, 3, replace=False)
                v = np.clip(pos[rp[0]] + F * (pos[rp[1]] - pos[rp[2]]), lb, ub)
                jr = rng.integers(dim)
                mask = rng.random(dim) <= CR
                mask[jr] = True
                u = np.where(mask, v, new_pos[i])
                fu = fobj(u)
                if fu < new_fit[i]:
                    new_pos[i] = u
                    new_fit[i] = fu
        pos, fit = new_pos, new_fit
        curve[t - 1] = fit.min()
    return float(fit.min()), pos[int(np.argmin(fit))].copy(), curve


def GWO(fobj, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_core(fobj, lb, ub, dim, N, T, seed, False, False)


def GWO_N(fobj, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_core(fobj, lb, ub, dim, N, T, seed, True, False)


def GWO_DE(fobj, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_core(fobj, lb, ub, dim, N, T, seed, False, True)


def IGWO(fobj, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_core(fobj, lb, ub, dim, N, T, seed, True, True)


def CGWO(fobj, lb, ub, dim, N=30, T=500, seed=0):
    return _gwo_core(fobj, lb, ub, dim, N, T, seed, False, False, chaos=True)


def SMA(fobj, lb, ub, dim, N=30, T=500, seed=0, z=0.03):
    rng = np.random.default_rng(seed)
    X = rng.random((N, dim)) * (ub - lb) + lb
    fit = np.array([fobj(x) for x in X])
    curve = np.zeros(T)
    for t in range(1, T + 1):
        order = np.argsort(fit)
        bF, wF = fit[order[0]], fit[order[-1]]
        bestX = X[order[0]].copy()
        denom = (wF - bF) if wF > bF else 1.0
        r = rng.random(N)
        W = np.zeros(N)
        for i in range(N):
            idx = order[i]
            val = np.log((bF - fit[idx]) / denom + 1)
            W[idx] = 1 + r[i] * val if i < N // 2 else 1 - r[i] * val
        W = np.clip(W, 0.1, 1.0)
        a = np.arctanh(1 - t / T)
        vb = rng.uniform(-a, a, (N, dim))
        vc = rng.uniform(-1, 1, (N, dim)) * (1 - t / T)
        for i in range(N):
            if rng.random() < z:
                X[i] = lb + rng.random(dim) * (ub - lb)
            else:
                p = math.tanh(abs(fit[i] - bF))
                A = rng.integers(N)
                while A == i:
                    A = rng.integers(N)
                B = rng.integers(N)
                while B == i or B == A:
                    B = rng.integers(N)
                if rng.random() < p:
                    X[i] = bestX + vb[i] * (W[i] * X[A] - X[B])
                else:
                    X[i] = vc[i] * X[i]
            X[i] = np.clip(X[i], lb, ub)
        fit = np.array([fobj(x) for x in X])
        curve[t - 1] = fit.min()
    return float(fit.min()), X[int(np.argmin(fit))].copy(), curve


def _levy(dim, rng, beta=1.5):
    sig = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
           / (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sig, dim)
    v = rng.normal(0, 1, dim)
    return u / (np.abs(v) ** (1 / beta))


def HHO(fobj, lb, ub, dim, N=30, T=500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((N, dim)) * (ub - lb) + lb
    fit = np.array([fobj(x) for x in X])
    bi = int(np.argmin(fit))
    rabbit, rabbitE = X[bi].copy(), fit[bi]
    curve = np.zeros(T)
    for t in range(1, T + 1):
        E = 2 * (2 * rng.random() - 1) * (1 - t / T)
        for i in range(N):
            Xi = X[i].copy()
            if abs(E) >= 1:
                if rng.random() >= 0.5:
                    j = rng.integers(N)
                    Xi = X[j] - rng.random() * np.abs(X[j] - 2 * rng.random() * X[i])
                else:
                    Xm = X.mean(axis=0)
                    Xi = (rabbit - Xm) - rng.random() * (lb + rng.random(dim) * (ub - lb))
            else:
                r = rng.random()
                J = 2 * (1 - rng.random())
                if r >= 0.5 and abs(E) < 0.5:
                    Xi = rabbit - E * np.abs(rabbit - X[i])
                elif r >= 0.5 and abs(E) >= 0.5:
                    Xi = (rabbit - X[i]) - E * np.abs(J * rabbit - X[i])
                elif r < 0.5 and abs(E) >= 0.5:
                    Y = rabbit - E * np.abs(J * rabbit - X[i])
                    Z = Y + rng.random(dim) * _levy(dim, rng)
                    fY = fobj(np.clip(Y, lb, ub))
                    fZ = fobj(np.clip(Z, lb, ub))
                    if fY < fit[i]:
                        Xi = Y
                    elif fZ < fit[i]:
                        Xi = Z
                else:
                    Xm = X.mean(axis=0)
                    Y = rabbit - E * np.abs(J * rabbit - Xm)
                    Z = Y + rng.random(dim) * _levy(dim, rng)
                    fY = fobj(np.clip(Y, lb, ub))
                    fZ = fobj(np.clip(Z, lb, ub))
                    if fY < fit[i]:
                        Xi = Y
                    elif fZ < fit[i]:
                        Xi = Z
            X[i] = np.clip(Xi, lb, ub)
        fit = np.array([fobj(x) for x in X])
        bi = int(np.argmin(fit))
        if fit[bi] < rabbitE:
            rabbitE, rabbit = fit[bi], X[bi].copy()
        curve[t - 1] = rabbitE
    return float(rabbitE), rabbit.copy(), curve


ALGO = {"GWO": GWO, "GWO_N": GWO_N, "GWO_DE": GWO_DE, "IGWO": IGWO,
        "CGWO": CGWO, "SMA": SMA, "HHO": HHO}


def bench(algos, funcs, runs=15, N=30, T=500):
    out = {}
    for a in algos:
        out[a] = {}
        for f in funcs:
            lb, ub = _bounds(f)
            dim = BOUNDS[f][2]
            fobj = FN[f]
            bests = np.zeros(runs)
            for r in range(runs):
                best, _, _ = ALGO[a](fobj, lb, ub, dim, N=N, T=T, seed=1000 + r)
                bests[r] = best
            out[a][f] = {"min": float(bests.min()), "mean": float(bests.mean()),
                         "std": float(bests.std(ddof=1))}
            print(f"  {a} {f}: mean={bests.mean():.4e} std={bests.std(ddof=1):.4e}", flush=True)
    return out


# ---------------------------------------------------------------- reliability
def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def norm_ppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def layered_bishop(H, beta, layers, cx, cy, R, nslices=80, tol=1e-7):
    L = H / math.tan(math.radians(beta))

    def yg(x):
        return np.where(x < 0, H, np.where(x > L, 0.0, H - x * math.tan(math.radians(beta))))

    xs = np.linspace(cx - R - 1, cx + R + 1, 4000)
    yt = yg(xs)
    d2 = R * R - (xs - cx) ** 2
    yb = cy - np.sqrt(np.where(d2 > 0, d2, np.nan))
    d = np.where(np.isfinite(yb), yt - yb, np.nan)
    d0 = d[:-1]
    d1 = d[1:]
    both = np.isfinite(d0) & np.isfinite(d1)
    s0 = np.sign(np.where(both, d0, 0.0))
    s1 = np.sign(np.where(both, d1, 0.0))
    chg = both & (s0 != s1) & (s0 != 0) & (s1 != 0)
    idx = np.where(chg)[0]
    roots = []
    for i in idx:
        xa, xb = xs[i], xs[i + 1]
        ga = d0[i]
        gb = d1[i]
        roots.append(xa - ga * (xb - xa) / (gb - ga + 1e-30))
    roots = sorted(set(round(v, 6) for v in roots))
    if len(roots) < 2:
        return None
    regions = []
    for a, b in zip(roots, roots[1:]):
        if b - a < 1e-6:
            continue
        sx = np.linspace(a, b, 120)
        hgt = yg(sx) - (cy - np.sqrt(np.maximum(R * R - (sx - cx) ** 2, 0)))
        hgt = np.where(np.isfinite(hgt) & (hgt > 0), hgt, 0.0)
        ov = max(0.0, min(b, L) - max(a, 0.0))
        if ov > 0.05 * L:
            regions.append((a, b, float(np.trapezoid(hgt, sx))))
    if not regions:
        return None
    x1, x2, _ = max(regions, key=lambda r: r[2])
    dx = (x2 - x1) / nslices
    xm = x1 + (np.arange(nslices) + 0.5) * dx
    ytop = yg(xm)
    rad = np.sqrt(np.maximum(R * R - (xm - cx) ** 2, 0.0))
    ybot = cy - rad
    h = ytop - ybot
    if np.any(h <= 0):
        return None
    # slice base layer -> strength
    c_arr = np.zeros(nslices)
    phi_arr = np.zeros(nslices)
    for i in range(nslices):
        yb_i = ybot[i]
        for lyr in layers:
            if lyr["bottom"] <= yb_i < lyr["top"]:
                c_arr[i] = lyr["c"]
                phi_arr[i] = lyr["phi"]
                break
        else:
            return None
    # weight by layer thickness within column
    W = np.zeros(nslices)
    for i in range(nslices):
        yb_i, yt_i = ybot[i], ytop[i]
        wsum = 0.0
        for lyr in layers:
            thick = max(0.0, min(yt_i, lyr["top"]) - max(yb_i, lyr["bottom"]))
            wsum += lyr["gamma"] * thick
        W[i] = wsum * dx
    sa = (cx - xm) / R
    ca = np.sqrt(np.maximum(1 - sa ** 2, 0.0))
    denom = np.sum(W * sa)
    if denom <= 0:
        return None
    tanp = np.tan(np.radians(phi_arr))
    F = np.sum(W * ca) / denom
    for _ in range(100):
        ma = ca + sa * tanp / F
        if np.any(ma <= 1e-9):
            return None
        Fn = np.sum((c_arr * dx + W * tanp) / ma) / denom
        if abs(Fn - F) < tol:
            return float(Fn)
        F = Fn
    return float(F)


def grid_search_layered(H, beta, layers, n=40):
    L = H / math.tan(math.radians(beta))
    cxs = np.linspace(-0.5 * H, L + H, n)
    cys = np.linspace(-0.5 * H, 2.5 * H, n)
    Rs = np.linspace(0.5 * H, 3.0 * H, n)
    best = (1e9, None)
    for cx in cxs:
        for cy in cys:
            for R in Rs:
                f = layered_bishop(H, beta, layers, cx, cy, R)
                if f is not None and f < best[0]:
                    best = (f, (float(cx), float(cy), float(R)))
    return best


def main():
    funcs12 = ["F1", "F2", "F3", "F5", "F7", "F9", "F10", "F11", "F12", "F13", "F21", "F23"]
    funcs23 = [f"F{i}" for i in range(1, 24)]
    runs = 15
    print("== Ablation (GWO / GWO-N / GWO-DE / IGWO) on 23 functions ==", flush=True)
    abl = bench(["GWO", "GWO_N", "GWO_DE", "IGWO"], funcs23, runs=runs)
    print("== Expanded comparison (CGWO / SMA / HHO) on 12 functions ==", flush=True)
    cmp = bench(["CGWO", "SMA", "HHO"], funcs12, runs=runs)

    # ---------------- reliability ----------------
    print("== Reliability (Monte Carlo) ==", flush=True)
    H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0
    # critical circle of the baseline slope (mean params)
    from sys import path as _sp
    _sp.append(os.path.join(os.path.dirname(ROOT), "第6章_敏感性分析", "代码"))
    import slope_utils as su
    (cx0, cy0, R0), Fs0 = su.optimize_slope(H0, A0, G0, C0, P0)
    n_mc = 200000
    rng = np.random.default_rng(7)
    # lognormal c (CoV 0.30), normal phi (CoV 0.15), normal gamma (CoV 0.05)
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
    beta = -norm_ppf(Pf)
    rel = {
        "Fs0": float(Fs0), "circle": [float(cx0), float(cy0), float(R0)],
        "n_mc": int(len(Fs)), "Pf": Pf, "beta": beta,
        "mean_Fs": float(np.mean(Fs)), "std_Fs": float(np.std(Fs)),
        "cov_Fs": float(np.std(Fs) / np.mean(Fs)),
    }
    # marginal: vary one parameter, others at mean
    marg = {}
    for name, arr in [("c", c_s), ("phi", phi_s), ("gamma", g_s)]:
        Fm = np.empty(n_mc)
        for i in range(n_mc):
            cc = arr[i] if name == "c" else C0
            pp = arr[i] if name == "phi" else P0
            gg = arr[i] if name == "gamma" else G0
            Fm[i] = su.bishop_fs(H0, A0, gg, cc, pp, cx0, cy0, R0, n_slices=40)
        Fm = Fm[~np.isnan(Fm)]
        pf = float(np.mean(Fm < 1.0))
        marg[name] = {"Pf": pf, "beta": -norm_ppf(pf), "std_Fs": float(np.std(Fm))}
    rel["marginal"] = marg
    print("  reliability:", json.dumps(rel, ensure_ascii=False), flush=True)

    # ---------------- layered / weak-interlayer ----------------
    print("== Layered slope (weak interlayer) ==", flush=True)
    # homogeneous strong reference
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
    with open(os.path.join(ROOT, "revision_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("DONE -> revision_results.json", flush=True)


if __name__ == "__main__":
    main()
