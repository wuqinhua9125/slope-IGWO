# -*- coding: utf-8 -*-
"""2-D response grids for Chapter 6 (contour figures)."""
import os
import time

import numpy as np

from slope_utils import (bishop_fs_masked, igwo_minimize, refine_local,
                         slope_extent)

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "..", "数据")
H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0


def grid2d(ax, ay, bx, by, na, nb, key_a, key_b, seed_base=1000,
           nw=12, mi=60):
    t0 = time.time()
    av = np.linspace(ax, ay, na)
    bv = np.linspace(bx, by, nb)
    Z = np.full((na, nb), np.nan)
    for i, va in enumerate(av):
        for j, vb in enumerate(bv):
            Hv, Av, Cv, Pv = H0, A0, C0, P0
            if key_a == "alpha":
                Av = va
            elif key_a == "c":
                Cv = va
            elif key_a == "phi":
                Pv = va
            if key_b == "alpha":
                Av = vb
            elif key_b == "c":
                Cv = vb
            elif key_b == "phi":
                Pv = vb
            L = slope_extent(Hv, Av)
            lb = [-0.8 * Hv, -2.0 * Hv, 0.4 * Hv]
            ub = [L + 1.5 * Hv, 2.5 * Hv, 3.5 * Hv]
            fobj = lambda q: bishop_fs_masked(q, Hv, Av, G0, Cv, Pv,
                                              n_slices=60)
            seed = seed_base + i * nb + j
            bx0, bf = igwo_minimize(fobj, lb, ub, n_wolves=nw, max_iter=mi,
                                    seed=seed)
            rx, rf = refine_local(fobj, bx0, lb, ub, seed=seed)
            val = rf if rf < bf else bf
            # Retry failed cells (penalty Fs=99) with heavier settings so the
            # grid is fully reproducible without any manual patching.
            if val >= 98.0:
                bx0, bf = igwo_minimize(fobj, lb, ub, n_wolves=30,
                                        max_iter=150, seed=seed)
                rx, rf = refine_local(fobj, bx0, lb, ub, seed=seed)
                val = rf if rf < bf else bf
            Z[i, j] = val
        print(f"row {i+1}/{na} done ({time.time()-t0:.0f}s elapsed)", flush=True)
    return av, bv, Z


def main():
    t0 = time.time()
    av, pv, Z_ap = grid2d(30.0, 60.0, 10.0, 35.0, 13, 11, "alpha", "phi")
    print("alpha-phi grid done", round(time.time()-t0, 1), "s", flush=True)
    cv, pv2, Z_cp = grid2d(0.0, 40.0, 10.0, 35.0, 9, 11, "c", "phi",
                           seed_base=3000)
    print("c-phi grid done", round(time.time()-t0, 1), "s", flush=True)
    np.savez(os.path.join(RES, "ch6_2d_grid.npz"),
             alpha=av, phi=pv, Z_alpha_phi=Z_ap,
             c=cv, phi_cp=pv2, Z_c_phi=Z_cp)
    print("saved ch6_2d_grid.npz", flush=True)


if __name__ == "__main__":
    main()
