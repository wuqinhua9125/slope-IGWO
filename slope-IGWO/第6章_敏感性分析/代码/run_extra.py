# -*- coding: utf-8 -*-
"""Local +/-20% perturbation runs and local sensitivity indices (Chapter 6).

This complements run_sensitivity.py (which writes the single-factor sweeps and
the global sensitivity indices). It re-optimizes the slip surface at 0.8x and
1.2x of each baseline parameter and appends the resulting ``local_20pct``
block to ``ch6_sens_index.json``. It does NOT modify ``ch6_sweeps.csv``.
"""
import json
import os

from run_sensitivity import optimize_point

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "..", "数据")
H0, A0, G0, C0, P0 = 10.0, 45.0, 20.0, 20.0, 20.0


def main():
    with open(os.path.join(RES, "ch6_sens_index.json"), encoding="utf-8") as f:
        idx = json.load(f)
    F0 = idx["baseline_Fs"]

    center = {"alpha": A0, "H": H0, "c": C0, "phi": P0}
    local = {}
    for key in ("alpha", "H", "c", "phi"):
        vals = []
        for fac in (0.8, 1.2):
            v = center[key] * fac
            Hv = v if key == "H" else H0
            Av = v if key == "alpha" else A0
            Cv = v if key == "c" else C0
            Pv = v if key == "phi" else P0
            seed = 500 + int(round(v * 10)) % 97
            _, fs = optimize_point(Hv, Av, G0, Cv, Pv, seed=seed)
            vals.append(fs)
            print("{}={:.3f} Fs={:.6f}".format(key, v, fs), flush=True)
        Flo, Fhi = vals
        local[key] = {
            "F_minus20": float(Flo),
            "F_plus20": float(Fhi),
            "dF_rel": float(abs(Fhi - Flo) / F0),
        }

    idx["local_20pct"] = local
    with open(os.path.join(RES, "ch6_sens_index.json"), "w",
              encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
    print(json.dumps(idx, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
