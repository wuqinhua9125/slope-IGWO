# -*- coding: utf-8 -*-
"""Chapter 6 sensitivity analysis: IGWO-Bishop coupled model.

Single-factor sweeps of slope angle / height / cohesion / friction angle,
slip-surface geometry tracking, sensitivity indices, and 2-D response grids.
"""
import json
import math
import os

import numpy as np

from slope_utils import bishop_fs_masked, igwo_minimize, refine_local, slope_extent

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "..", "数据")
os.makedirs(RES, exist_ok=True)

# baseline slope (case 1 in Chapter 5)
H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0


def optimize_point(H, A, G, C, P, seed=42, n_slices=80):
    L = slope_extent(H, A)
    lb = [-0.8 * H, -2.0 * H, 0.4 * H]
    ub = [L + 1.5 * H, 2.5 * H, 3.5 * H]
    fobj = lambda q: bishop_fs_masked(q, H, A, G, C, P, n_slices=n_slices)
    bx, bf = igwo_minimize(fobj, lb, ub, n_wolves=20, max_iter=100, seed=seed)
    rx, rf = refine_local(fobj, bx, lb, ub, seed=seed)
    if rf < bf:
        bx, bf = rx, rf
    return bx, bf


def slip_features(H, A, cx, cy, R):
    """Geometry of the critical slip surface (in the chapter coordinate
    system: crest at (0, H), toe at (L, 0), slope descends to the right)."""
    L = slope_extent(H, A)
    mode = "upper" if cy < 0 else "lower"
    xs = np.linspace(min(cx - R - 1.0, -1.0), max(cx + R + 1.0, L + 2.0), 3000)
    from slope_utils import ground_y, arc_y
    yg = ground_y(xs, H, A)
    yb = arc_y(xs, cx, cy, R, mode)
    d = np.where(np.isfinite(yb), yg - yb, np.nan)
    inside = np.isfinite(d)
    # crossing points (ground/arc)
    touch = inside & (np.abs(d) <= 1e-7)
    cr = list(xs[touch])
    d0 = np.where(np.isfinite(d[:-1]), d[:-1], np.nan)
    d1 = np.where(np.isfinite(d[1:]), d[1:], np.nan)
    both = np.isfinite(d0) & np.isfinite(d1)
    s0 = np.sign(np.where(both, d0, 0.0))
    s1 = np.sign(np.where(both, d1, 0.0))
    chg = both & (s0 != s1)
    if chg.any():
        x0 = xs[:-1][chg]
        dd = np.where(chg, d1 - d0, np.nan)
        tt = -np.where(chg, d0, np.nan) / (dd + 1e-30)
        cr.extend(x0 + tt[chg] * (xs[1:] - xs[:-1])[chg])
    cr = sorted(set(round(v, 6) for v in cr))
    if len(cr) < 2:
        return None
    best = None
    for a0, b0 in zip(cr, cr[1:]):
        sx = np.linspace(a0, b0, 200)
        hgt = ground_y(sx, H, A) - arc_y(sx, cx, cy, R, mode)
        hgt = np.where(np.isfinite(hgt) & (hgt > 0), hgt, 0.0)
        area = float(np.trapezoid(hgt, sx))
        ov = max(0.0, min(b0, L) - max(a0, 0.0))
        if ov > 0.05 * L and area > 0:
            if best is None or area > best[0]:
                best = (area, a0, b0)
    if best is None:
        return None
    _, x1, x2 = best
    sx = np.linspace(x1, x2, 500)
    hgt = ground_y(sx, H, A) - arc_y(sx, cx, cy, R, mode)
    depth = float(np.nanmax(np.where(np.isfinite(hgt) & (hgt > 0), hgt, 0.0)))
    return {
        "cx": float(cx), "cy": float(cy), "R": float(R), "mode": mode,
        "x1": float(x1), "x2": float(x2), "span": float(x2 - x1),
        "depth": depth,
    }


def main():
    rows = []
    # ---- single-factor sweeps
    sweeps = [
        ("alpha", "alpha_deg", np.arange(30.0, 62.5 + 1e-9, 2.5), H0, None, G0, C0, P0),
        ("H", "H", np.arange(5.0, 25.0 + 1e-9, 2.5), None, A0, G0, C0, P0),
        ("c", "c", np.arange(0.0, 40.0 + 1e-9, 5.0), H0, A0, G0, None, P0),
        ("phi", "phi_deg", np.arange(10.0, 35.0 + 1e-9, 2.5), H0, A0, G0, C0, None),
    ]
    for key, pname, vals, H, A, G, C, P in sweeps:
        for v in vals:
            Hv = v if key == "H" else H0
            Av = v if key == "alpha" else A0
            Gv = G0
            Cv = v if key == "c" else C0
            Pv = v if key == "phi" else P0
            seed = 42 + int(round(v * 10)) % 97
            (cx, cy, R), fs = optimize_point(Hv, Av, Gv, Cv, Pv, seed=seed)
            feat = slip_features(Hv, Av, cx, cy, R)
            rows.append({
                "param": key, pname: v, "H": Hv, "alpha": Av, "c": Cv,
                "phi": Pv, "Fs": fs, "cx": float(cx), "cy": float(cy),
                "R": float(R), **(feat or {}),
            })
            print(f"{key}={v:g} Fs={fs:.4f} ({cx:.2f},{cy:.2f},{R:.2f})",
                  flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "ch6_sweeps.csv"), index=False, encoding="utf-8-sig")

    # ---- sensitivity indices
    F0 = float(df[(df.param == "alpha") & (abs(df.alpha - 45.0) < 1e-9)].Fs.iloc[0])
    out = {"baseline_Fs": F0}
    for key, pname in [("alpha", "alpha"), ("H", "H"), ("c", "c"), ("phi", "phi")]:
        sub = df[df.param == key]
        fmin, fmax = sub.Fs.min(), sub.Fs.max()
        p0 = {"alpha": A0, "H": H0, "c": C0, "phi": P0}[key]
        pmin, pmax = sub[pname].min(), sub[pname].max()
        out[key] = {
            "F_min": float(fmin), "F_max": float(fmax),
            "F_span": float(fmax - fmin),
            "rel_span": float((fmax - fmin) / F0),
            "p_min": float(pmin), "p_max": float(pmax),
            "SI_norm": float(((fmax - fmin) / F0) / ((pmax - pmin) / p0)),
        }
        # critical value where Fs = 1.0
        vals = sub[pname].values
        fs = sub.Fs.values
        crit = None
        if (fs - 1.0).min() <= 0 <= (fs - 1.0).max():
            # linear interpolation of the crossing
            idx = np.argsort(vals)
            vv, ff = vals[idx], fs[idx]
            for i in range(len(vv) - 1):
                if (ff[i] - 1.0) * (ff[i + 1] - 1.0) <= 0:
                    t = (1.0 - ff[i]) / (ff[i + 1] - ff[i] + 1e-30)
                    crit = float(vv[i] + t * (vv[i + 1] - vv[i]))
                    break
        out[key]["Fs_crit"] = crit

    with open(os.path.join(RES, "ch6_sens_index.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("sensitivity indices:", json.dumps(out, ensure_ascii=False, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
