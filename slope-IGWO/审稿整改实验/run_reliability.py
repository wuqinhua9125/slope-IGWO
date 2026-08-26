# -*- coding: utf-8 -*-
"""Reproducible Monte-Carlo reliability analysis of the baseline slope
(Section 6.4, Table 21).

The critical circle is obtained by IGWO + local refinement on the mean
parameters. c follows a lognormal distribution (CoV = 0.30), phi and gamma
follow normal distributions (CoV = 0.15 / 0.05). N = 30000 samples, seed 7.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(os.path.dirname(ROOT), "第6章_敏感性分析", "代码"))
import slope_utils as su


def norm_ppf(p):
    """Inverse standard normal CDF (Acklam's algorithm)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)

H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0
N_MC = 30000
SEED = 7


def mc_fs(carr, phiarr, garr, circle, n_slices=40):
    cx, cy, R = circle
    Fs = np.empty(len(carr))
    for i in range(len(carr)):
        Fs[i] = su.bishop_fs(H0, A0, garr[i], carr[i], phiarr[i],
                             cx, cy, R, n_slices=n_slices)
    Fs = Fs[~np.isnan(Fs)]
    pf = float(np.mean(Fs < 1.0))
    return {
        "mean_Fs": float(np.mean(Fs)),
        "std_Fs": float(np.std(Fs)),
        "cov_Fs": float(np.std(Fs) / np.mean(Fs)),
        "Pf": pf,
        "beta": -norm_ppf(pf) if 0 < pf < 1 else float("inf"),
        "n_valid": int(len(Fs)),
    }


def main():
    (cx0, cy0, R0), Fs0 = su.optimize_slope(H0, A0, G0, C0, P0)
    rng = np.random.default_rng(SEED)
    cov_c, cov_phi, cov_g = 0.30, 0.15, 0.05
    sig_ln = math.sqrt(math.log(1 + cov_c ** 2))
    mu_ln = math.log(C0) - 0.5 * sig_ln ** 2
    c_s = rng.lognormal(mu_ln, sig_ln, N_MC)
    phi_s = rng.normal(P0, P0 * cov_phi, N_MC)
    g_s = rng.normal(G0, G0 * cov_g, N_MC)

    circle = (float(cx0), float(cy0), float(R0))
    out = {
        "baseline": {
            "H": H0, "beta_deg": A0, "gamma": G0, "c": C0, "phi_deg": P0,
            "Fs0": float(Fs0), "circle": list(circle),
        },
        "settings": {
            "n_mc": N_MC, "seed": SEED,
            "c_dist": "lognormal(mean=20 kPa, CoV=0.30)",
            "phi_dist": "normal(mean=20 deg, CoV=0.15)",
            "gamma_dist": "normal(mean=20 kN/m3, CoV=0.05)",
            "n_slices": 40,
        },
        "all": mc_fs(c_s, phi_s, g_s, circle),
        "c_only": mc_fs(c_s, np.full(N_MC, P0), np.full(N_MC, G0), circle),
        "phi_only": mc_fs(np.full(N_MC, C0), phi_s, np.full(N_MC, G0), circle),
        "gamma_only": mc_fs(np.full(N_MC, C0), np.full(N_MC, P0), g_s, circle),
    }
    dst = os.path.join(ROOT, "reliability_results.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("saved ->", dst, flush=True)


if __name__ == "__main__":
    main()
