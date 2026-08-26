# -*- coding: utf-8 -*-
"""Generate the slope-case ablation convergence curve (Fig. 6)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["ps.fonttype"] = 3

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.append(os.path.join(os.path.dirname(ROOT), "第6章_敏感性分析", "代码"))
import slope_utils as su
from run_experiments_v2 import GWO, GWO_N, GWO_DE, IGWO

H, A, G, C, P = 10.0, 45.0, 20.0, 20.0, 20.0
L = su.slope_extent(H, A)
LB = np.array([-0.8 * H, -2.0 * H, 0.4 * H])
UB = np.array([L + 1.5 * H, 2.5 * H, 3.5 * H])
fobj = lambda x: su.bishop_fs_masked(x, H, A, G, C, P, n_slices=40)


def mean_curve(fnc, runs=10, N=30, T=100):
    curves = np.zeros((runs, T))
    for r in range(runs):
        _, _, c = fnc(fobj, LB, UB, 3, N=N, T=T, seed=20000 + r)
        curves[r] = c
    return curves.mean(axis=0)


def main():
    algos = [("GWO", GWO), ("GWO-N", GWO_N), ("GWO-DE", GWO_DE), ("IGWO", IGWO)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, fnc in algos:
        c = mean_curve(fnc)
        ax.plot(np.arange(1, len(c) + 1), c, lw=1.6, label=name)
    ax.set_xlabel("迭代次数")
    ax.set_ylabel("平均最优安全系数")
    ax.set_title("边坡算例消融收敛曲线（30 次独立运行均值）")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    stem = os.path.join(ROOT, "图6_边坡消融收敛曲线")
    fig.savefig(stem + ".png", dpi=300)
    fig.savefig(stem + ".svg")
    fig.savefig(stem + ".eps")
    fig.savefig(stem + ".pdf")
    plt.close(fig)
    print("saved ->", stem + ".[png/svg/eps/pdf]", flush=True)


if __name__ == "__main__":
    main()
