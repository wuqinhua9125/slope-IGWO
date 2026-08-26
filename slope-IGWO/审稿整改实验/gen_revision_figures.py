# -*- coding: utf-8 -*-
"""Generate the three new figures for the revision (Fig.17/18/19)."""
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
sys.path.insert(0, os.path.dirname(ROOT))
from run_experiments_v2 import GWO, GWO_N, GWO_DE, IGWO, CGWO, SMA, HHO
from run_experiments import FN, BOUNDS, _bounds


def save_all(fig, stem, dpi=300):
    fig.savefig(stem + ".png", dpi=dpi)
    fig.savefig(stem + ".svg")
    fig.savefig(stem + ".eps")
    fig.savefig(stem + ".pdf")


def mean_curve(alg_fn, fn, runs=8, N=30, T=500):
    lb, ub = _bounds(fn)
    dim = BOUNDS[fn][2]
    fobj = FN[fn]
    curves = np.zeros((runs, T))
    for r in range(runs):
        _, _, c = alg_fn(fobj, lb, ub, dim, N=N, T=T, seed=1000 + r)
        curves[r] = c
    return curves.mean(axis=0)


def fig17():
    funcs = [("F1", "Sphere (F1)"), ("F9", "Rastrigin (F9)"), ("F8", "Schwefel (F8)")]
    algos = [("GWO", GWO, "-"), ("GWO_N", GWO_N, "--"), ("GWO_DE", GWO_DE, "-."), ("IGWO", IGWO, "-")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    for ax, (fn, title) in zip(axes, funcs):
        for name, fnc, ls in algos:
            c = mean_curve(fnc, fn)
            ax.semilogy(np.arange(1, len(c) + 1), np.maximum(c, 1e-300), ls, lw=1.4, label=name)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("迭代次数")
        ax.set_ylabel("平均最优适应度")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, ncol=1)
    fig.tight_layout()
    stem = os.path.join(ROOT, "图5_消融实验收敛曲线")
    save_all(fig, stem)
    plt.close(fig)
    return stem + ".png"


def fig19():
    funcs = [("F1", "Sphere (F1)"), ("F5", "Rosenbrock (F5)"), ("F21", "Shekel (F21)")]
    algos = [("GWO", GWO), ("CGWO", CGWO), ("SMA", SMA), ("HHO", HHO), ("IGWO", IGWO)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4))
    for ax, (fn, title) in zip(axes, funcs):
        for name, fnc in algos:
            c = mean_curve(fnc, fn)
            ax.semilogy(np.arange(1, len(c) + 1), np.maximum(np.abs(c), 1e-300), lw=1.4, label=name)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("迭代次数")
        ax.set_ylabel("平均最优适应度")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    stem = os.path.join(ROOT, "图7_五算法收敛曲线")
    save_all(fig, stem)
    plt.close(fig)
    return stem + ".png"


def fig18():
    H, beta = 10.0, 45.0
    L = H / np.tan(np.radians(beta))

    def ground(x):
        return np.where(x < 0, H, np.where(x > L, 0.0, H - x * np.tan(np.radians(beta))))

    circles = {
        "A 均质强土 (Fs=1.710)": (10.52, 13.62, 13.62),
        "B 含软弱夹层 (Fs=0.925)": (6.21, 10.52, 8.45),
        "C 双层上弱下强 (Fs=1.504)": (5.34, 12.59, 8.45),
    }
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xg = np.linspace(-4, L + 4, 500)
    ax.plot(xg, ground(xg), "k-", lw=2, label="坡面")
    # layer boundaries (weak interlayer at y=2..4)
    for y in (2.0, 4.0):
        ax.plot([-4, L + 4], [y, y], "k--", lw=0.8)
    ax.text(L + 2.6, 3.0, "软弱夹层\n(2~4 m)", fontsize=9, ha="left", va="center")
    for name, (cx, cy, R) in circles.items():
        xs = np.linspace(cx - R, cx + R, 600)
        d2 = R * R - (xs - cx) ** 2
        ok = d2 >= 0
        yb = cy - np.sqrt(np.where(ok, d2, np.nan))
        ax.plot(xs, yb, lw=2, label=name)
    ax.set_xlim(-4, L + 6)
    ax.set_ylim(-2.5, 16)
    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    stem = os.path.join(ROOT, "图13_分层边坡滑面对比")
    save_all(fig, stem)
    plt.close(fig)
    return stem + ".png"


if __name__ == "__main__":
    print("fig17 ->", fig17(), flush=True)
    print("fig19 ->", fig19(), flush=True)
    print("fig18 ->", fig18(), flush=True)
