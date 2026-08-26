# -*- coding: utf-8 -*-
"""Bishop simplified method + IGWO global optimization (Chapter 6).

Geometry: crest at (0, H), toe at (L, 0), slope face descends to the right.
Slip surface: circular arc (lower arc of a circle), soil mass above the arc.
"""
import math

import numpy as np


def ground_y(x, H, alpha_deg):
    """Ground profile elevation at horizontal coordinate x."""
    L = H / math.tan(math.radians(alpha_deg))
    x = np.asarray(x, dtype=float)
    y = np.where(x < 0.0, H, np.where(x > L, 0.0, H - x * math.tan(math.radians(alpha_deg))))
    return y


def slope_extent(H, alpha_deg):
    return H / math.tan(math.radians(alpha_deg))


def arc_y(x, cx, cy, R, mode="lower"):
    """Arc elevation of slip circle at x (nan where x outside circle).

    mode='lower': center above slope, sliding mass above the lower arc.
    mode='upper': center below slope, sliding mass above the upper arc.
    """
    d2 = R * R - (x - cx) ** 2
    s = np.sqrt(np.where(d2 > 0, d2, np.nan))
    return cy + s if mode == "upper" else cy - s


def bishop_fs(H, alpha_deg, gamma, c, phi_deg, cx, cy, R, n_slices=60,
              sub=5, tol=1e-6, max_iter=40, mode="lower"):
    """Bishop simplified safety factor for a given circular slip surface."""
    L = slope_extent(H, alpha_deg)
    # ---- find ground/arc crossing points on a dense grid (vectorised)
    xs = np.linspace(min(cx - R - 1.0, -1.0), max(cx + R + 1.0, L + 2.0), 3000)
    yg = ground_y(xs, H, alpha_deg)
    yb = arc_y(xs, cx, cy, R, mode)
    inside = np.isfinite(yb)
    if not inside.any():
        return None
    d = np.where(inside, yg - yb, np.nan)
    touch = inside & (np.abs(d) <= 1e-7)
    crossings = list(xs[touch])
    d0 = np.where(np.isfinite(d[:-1]), d[:-1], np.nan)
    d1 = np.where(np.isfinite(d[1:]), d[1:], np.nan)
    both = np.isfinite(d0) & np.isfinite(d1)
    s0 = np.sign(np.where(both, d0, 0.0))
    s1 = np.sign(np.where(both, d1, 0.0))
    chg = both & (s0 != s1)
    x0 = xs[:-1][chg]
    dd = np.where(chg, d1 - d0, np.nan)
    tt = np.where(chg, -np.where(chg, d0, np.nan) / (dd + 1e-30), np.nan)
    crossings.extend(x0 + tt[chg] * (xs[1:] - xs[:-1])[chg])
    crossings = sorted(set(round(v, 9) for v in crossings))
    if len(crossings) < 2:
        return None

    # ---- candidate mass regions between consecutive crossings
    regions = []
    for a, b in zip(crossings, crossings[1:]):
        if b - a < 1e-6:
            continue
        sx = np.linspace(a, b, 160)
        hgt = ground_y(sx, H, alpha_deg) - arc_y(sx, cx, cy, R, mode)
        hgt = np.where(np.isfinite(hgt) & (hgt > 0.0), hgt, 0.0)
        area = float(np.trapezoid(hgt, sx))
        # overlap with the slope face [0, L]
        overlap = max(0.0, min(b, L) - max(a, 0.0))
        regions.append((a, b, area, overlap))
    if not regions:
        return None
    # pick the region with the largest soil area, require face overlap
    regions = [r for r in regions if r[3] > 0.05 * L]
    if not regions:
        return None
    x1, x2, area0, _ = max(regions, key=lambda r: r[2])
    if x2 - x1 < 0.15 * L or not (area0 > 0.0):
        return None

    # ---- build slices by sub-sampling (vectorised)
    phi = math.radians(phi_deg)
    tanp = math.tan(phi)
    x_edges = np.linspace(x1, x2, n_slices + 1)
    xa = x_edges[:-1]
    xb = x_edges[1:]
    sxs = (np.linspace(0.0, 1.0, sub + 1)[None, :] * (xb - xa)[:, None]
           + xa[:, None])
    hgt = ground_y(sxs, H, alpha_deg) - arc_y(sxs, cx, cy, R, mode)
    hgt = np.clip(np.where(np.isfinite(hgt), hgt, 0.0), 0.0, None)
    areas = np.trapezoid(hgt, sxs, axis=1)
    keep = areas > 0.0
    areas = areas[keep]
    xa, xb = xa[keep], xb[keep]
    if keep.sum() < 2:
        return None
    xm = 0.5 * (xa + xb)
    b = xb - xa
    rad = np.sqrt(np.maximum(R * R - (xm - cx) ** 2, 0.0))
    dy_dx = np.where(rad > 0, (xm - cx) / rad, 0.0)
    if mode == "upper":
        dy_dx = -dy_dx
    theta = np.arctan(dy_dx)
    sin_t = np.where(mode == "upper", np.sin(theta), -np.sin(theta))
    cos_t = np.cos(theta)
    W = gamma * areas
    denom_sum = float(np.sum(W * sin_t))
    if denom_sum <= 1e-12:
        return None

    # ---- Bishop iteration
    F = 1.5
    for _ in range(max_iter):
        m = cos_t + sin_t * tanp / F
        if np.any(m <= 1e-9):
            return None
        num = float(np.sum((c * b + W * tanp) / m))
        Fn = num / denom_sum
        if not math.isfinite(Fn) or Fn <= 0:
            return None
        if abs(Fn - F) < tol:
            return Fn
        F = Fn
    return F if math.isfinite(F) else None


def bishop_fs_masked(params, H, alpha_deg, gamma, c, phi_deg, n_slices=60,
                     mode="lower"):
    """Wrapper returning a large penalty for invalid slip circles."""
    cx, cy, R = params
    f = bishop_fs(H, alpha_deg, gamma, c, phi_deg, cx, cy, R, n_slices=n_slices)
    if f is None:
        f = bishop_fs(H, alpha_deg, gamma, c, phi_deg, cx, cy, R,
                      n_slices=n_slices, mode="upper")
    return 99.0 if (f is None or not math.isfinite(f)) else f


# ------------------------------------------------------------------ IGWO
def igwo_minimize(fobj, lb, ub, n_wolves=24, max_iter=150, seed=42,
                  F_sc=0.5, CR=0.9):
    """IGWO: GWO with nonlinear convergence factor + late-stage DE/rand/1."""
    rng = np.random.default_rng(seed)
    dim = len(lb)
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    pos = lb + rng.random((n_wolves, dim)) * (ub - lb)
    fit = np.array([fobj(p) for p in pos])
    best_idx = int(np.argmin(fit))
    best_pos = pos[best_idx].copy()
    best_fit = fit[best_idx]

    for t in range(1, max_iter + 1):
        a = 2.0 - 2.0 * (t / max_iter) ** 1.5   # nonlinear convergence factor
        order = np.argsort(fit)
        alpha, beta, delta = pos[order[0]], pos[order[1]], pos[order[2]]
        new_pos = np.empty_like(pos)
        for i in range(n_wolves):
            xi = pos[i]
            upd = np.zeros(dim)
            for leader in (alpha, beta, delta):
                A = 2.0 * a * rng.random(dim) - a
                C = 2.0 * rng.random(dim)
                D = np.abs(C * leader - xi)
                upd += leader - A * D
            upd /= 3.0
            new_pos[i] = np.clip(upd, lb, ub)
        # late-stage DE/rand/1 mutation + binomial crossover + greedy selection
        if t >= max_iter * 0.5:
            for i in range(n_wolves):
                rp = rng.choice(n_wolves, 3, replace=False)
                v = pos[rp[0]] + F_sc * (pos[rp[1]] - pos[rp[2]])
                v = np.clip(v, lb, ub)
                mask = rng.random(dim) <= CR
                mask[rng.integers(0, dim)] = True
                u = np.where(mask, v, new_pos[i])
                if fobj(u) < fobj(new_pos[i]):
                    new_pos[i] = u
        pos = new_pos
        fit = np.array([fobj(p) for p in pos])
        bi = int(np.argmin(fit))
        if fit[bi] < best_fit:
            best_fit, best_pos = fit[bi], pos[bi].copy()
    return best_pos, best_fit


def refine_local(fobj, x0, lb, ub, step=0.08, iters=30, seed=7):
    """Coordinate-descent refinement of an IGWO solution."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, float).copy()
    f = fobj(x)
    for _ in range(iters):
        improved = False
        for d in range(len(x)):
            for sgn in (1.0, -1.0):
                xn = x.copy()
                xn[d] = np.clip(xn[d] + sgn * step, lb[d], ub[d])
                fn = fobj(xn)
                if fn < f - 1e-10:
                    x, f = xn, fn
                    improved = True
        if not improved:
            step *= 0.5
    return x, f


def optimize_slope(H, alpha_deg, gamma, c, phi_deg, seed=42, n_slices=60):
    """Full IGWO-Bishop search for the minimum-Fs circular slip surface."""
    L = slope_extent(H, alpha_deg)
    lb = [-0.8 * H, -2.0 * H, 0.4 * H]
    ub = [L + 1.5 * H, 2.5 * H, 3.5 * H]
    fobj = lambda p: bishop_fs_masked(p, H, alpha_deg, gamma, c, phi_deg,
                                      n_slices=n_slices)
    bx, bf = igwo_minimize(fobj, lb, ub, seed=seed)
    rx, rf = refine_local(fobj, bx, lb, ub, seed=seed)
    if rf < bf:
        bx, bf = rx, rf
    return bx, bf


if __name__ == "__main__":
    # Classic benchmark: H=10 m, beta=45 deg, gamma=20, c=20, phi=20
    H0, a0, g0, c0, p0 = 10.0, 45.0, 20.0, 20.0, 20.0
    res, fs = optimize_slope(H0, a0, g0, c0, p0)
    print("cx,cy,R =", np.round(res, 3), " Fs =", round(fs, 4))
