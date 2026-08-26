# -*- coding: utf-8 -*-
"""Generate all Chapter 6 figures (sensitivity analysis)."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from slope_utils import ground_y, slope_extent

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "..", "数据")
FIG = os.path.join(ROOT, "..", "图片")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

RED = "#c43a2b"
BLUE = "#2f6fb2"
GREEN = "#2f9e5f"
ORANGE = "#c07a1f"
PURPLE = "#7b4f9e"


def style_ax(ax):
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_single_factor(key, xlabel, fname, crit_label=None, crit_pos=None,
                       x_annot=None, y_annot=None):
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    sub = df[df.param == key]
    x = sub[key].values
    f = sub.Fs.values
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(x, f, "-o", color=RED, lw=2.0, ms=5, mfc="white", mew=1.4,
            label="IGWO-Bishop模型")
    ax.axhline(1.0, color="k", ls="--", lw=1.2, alpha=0.7, label="临界状态 F=1.0")
    # baseline point
    if key in ("alpha", "H", "c", "phi"):
        p0 = {"alpha": 45.0, "H": 10.0, "c": 20.0, "phi": 20.0}[key]
        if key == "alpha" or True:
            pass
    idx = json.load(open(os.path.join(RES, "ch6_sens_index.json"),
                         encoding="utf-8"))
    crit = idx[key]["Fs_crit"]
    if crit is not None and idx[key]["F_min"] <= 1.0 <= idx[key]["F_max"]:
        ax.axvline(crit, color=GREEN, ls="-.", lw=1.2, alpha=0.8)
        if crit_pos:
            ax.annotate(crit_label, xy=(crit, 1.0), xytext=crit_pos,
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1),
                        fontsize=10, color=GREEN, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel("安全系数 F", fontsize=11)
    ax.set_title("", fontsize=12)
    ax.set_xlim(x.min() - 0.05 * (x.max() - x.min()),
                x.max() + 0.05 * (x.max() - x.min()))
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    style_ax(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), bbox_inches="tight")
    plt.close()
    print("saved", fname)


def fig_alpha():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    sub = df[df.param == "alpha"]
    x, f = sub.alpha.values, sub.Fs.values
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(x, f, "-o", color=RED, lw=2.0, ms=5, mfc="white", mew=1.4)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(45.0, color=BLUE, ls=":", lw=1.2, alpha=0.7)
    ax.plot(45.0, 1.2662, "s", color=BLUE, ms=7, zorder=5)
    ax.annotate("基准工况 (45°, F=1.266)", xy=(45.0, 1.2662),
                xytext=(36.5, 1.52), fontsize=9.5, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax.axvline(60.65, color=GREEN, ls="-.", lw=1.2, alpha=0.85)
    ax.annotate("临界坡角 α≈60.7°", xy=(60.65, 1.0), xytext=(51.5, 0.90),
                fontsize=10, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax.set_xlabel("坡角 α/(°)", fontsize=11)
    ax.set_ylabel("安全系数 F", fontsize=11)
    ax.set_title("坡角对边坡安全系数的影响", fontsize=12)
    ax.set_xlim(29, 64)
    style_ax(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "图15_坡角对安全系数影响.png"), bbox_inches="tight")
    plt.close()
    print("saved fig6_1_alpha.png")


def fig_height():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    sub = df[df.param == "H"]
    x, f = sub.H.values, sub.Fs.values
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(x, f, "-o", color=RED, lw=2.0, ms=5, mfc="white", mew=1.4)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(10.0, color=BLUE, ls=":", lw=1.2, alpha=0.7)
    ax.plot(10.0, 1.2662, "s", color=BLUE, ms=7, zorder=5)
    ax.axvline(16.20, color=GREEN, ls="-.", lw=1.2, alpha=0.85)
    ax.annotate("临界坡高 H≈16.2 m", xy=(16.20, 1.0), xytext=(10.8, 0.86),
                fontsize=10, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax.set_xlabel("坡高 H/m", fontsize=11)
    ax.set_ylabel("安全系数 F", fontsize=11)
    ax.set_title("坡高对边坡安全系数的影响", fontsize=12)
    ax.set_xlim(4, 26)
    style_ax(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_2_height.png"), bbox_inches="tight")
    plt.close()
    print("saved fig6_2_height.png")


def fig_cohesion():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    sub = df[df.param == "c"]
    x, f = sub.c.values, sub.Fs.values
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(x, f, "-o", color=RED, lw=2.0, ms=5, mfc="white", mew=1.4)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(20.0, color=BLUE, ls=":", lw=1.2, alpha=0.7)
    ax.plot(20.0, 1.2662, "s", color=BLUE, ms=7, zorder=5)
    ax.axvline(12.47, color=GREEN, ls="-.", lw=1.2, alpha=0.85)
    ax.annotate("临界黏聚力 c≈12.5 kPa", xy=(12.47, 1.0), xytext=(16.0, 0.62),
                fontsize=10, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax.set_xlabel("黏聚力 c/kPa", fontsize=11)
    ax.set_ylabel("安全系数 F", fontsize=11)
    ax.set_title("黏聚力对边坡安全系数的影响", fontsize=12)
    ax.set_xlim(-1, 41)
    style_ax(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "图16_黏聚力对安全系数影响.png"), bbox_inches="tight")
    plt.close()
    print("saved fig6_3_cohesion.png")


def fig_friction():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    sub = df[df.param == "phi"]
    x, f = sub.phi.values, sub.Fs.values
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    ax.plot(x, f, "-o", color=RED, lw=2.0, ms=5, mfc="white", mew=1.4)
    ax.axhline(1.0, color="k", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(20.0, color=BLUE, ls=":", lw=1.2, alpha=0.7)
    ax.plot(20.0, 1.2662, "s", color=BLUE, ms=7, zorder=5)
    ax.axvline(11.66, color=GREEN, ls="-.", lw=1.2, alpha=0.85)
    ax.annotate("临界内摩擦角 φ≈11.7°", xy=(11.66, 1.0), xytext=(16.0, 0.82),
                fontsize=10, color=GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
    ax.set_xlabel("内摩擦角 φ/(°)", fontsize=11)
    ax.set_ylabel("安全系数 F", fontsize=11)
    ax.set_title("内摩擦角对边坡安全系数的影响", fontsize=12)
    ax.set_xlim(9, 36)
    style_ax(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_4_friction.png"), bbox_inches="tight")
    plt.close()
    print("saved fig6_4_friction.png")


def draw_slope(ax, H, A, L, color="0.35"):
    xx = np.linspace(-2.5, L + 3.0, 300)
    ax.plot(xx, ground_y(xx, H, A), color=color, lw=1.6, zorder=2)
    ax.plot([0, L], [H, 0], color=color, lw=1.6, zorder=2)
    ax.fill_between([0, L], [H, 0], 0, color="0.88", zorder=1)


def draw_arc(ax, cx, cy, R, x1, x2, color, label=None, ls="-"):
    xs = np.linspace(x1, x2, 400)
    ys = cy - np.sqrt(np.maximum(R * R - (xs - cx) ** 2, 0.0))
    ax.plot(xs, ys, color=color, lw=2.2, ls=ls, label=label, zorder=4)
    ax.plot([cx], [cy], "o", color=color, ms=6, zorder=5)


def fig_slipsurface_alpha():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    cases = [(35.0, "35°"), (45.0, "45°"), (55.0, "55°")]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), dpi=300)
    for ax, (a, lab) in zip(axes, cases):
        sub = df[(df.param == "alpha") & (abs(df.alpha - a) < 1e-9)].iloc[0]
        H = sub.H
        L = slope_extent(H, a)
        draw_slope(ax, H, a, L)
        draw_arc(ax, sub.cx, sub.cy, sub.R, sub.x1, sub.x2, RED)
        ax.annotate("O(%0.1f, %0.1f)" % (sub.cx, sub.cy),
                    xy=(sub.cx, sub.cy), xytext=(sub.cx + 0.7, sub.cy + 0.7),
                    fontsize=8.5, color=RED,
                    arrowprops=dict(arrowstyle="->", color=RED, lw=0.9))
        ax.plot([sub.x1, sub.x2], [sub.H, 0.0], "o", color=BLUE, ms=5)
        ax.text(sub.x2 + 0.25, 0.25, "坡趾", fontsize=9, color=BLUE)
        ax.text(sub.x1 - 2.4, sub.H - 0.9, "坡顶", fontsize=9, color=BLUE)
        ax.set_title("α=%s, F=%.3f" % (lab, sub.Fs), fontsize=11)
        ax.set_xlim(-3.0, L + 3.5)
        ax.set_ylim(-4.0, H + 3.0)
        ax.set_aspect("equal")
        ax.set_xlabel("水平距离 x/m", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("高程 y/m", fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)
    fig.suptitle("不同坡角下最危险滑动面位置对比", fontsize=12.5)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(os.path.join(FIG, "图17_不同坡角下滑面位置.png"),
                bbox_inches="tight")
    plt.close()
    print("saved fig6_5_slipsurface_alpha.png")


def fig_slipsurface_cohesion():
    df = pd.read_csv(os.path.join(RES, "ch6_sweeps.csv"))
    H, A = 10.0, 45.0
    L = slope_extent(H, A)
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=300)
    draw_slope(ax, H, A, L)
    colors = {10.0: ORANGE, 20.0: BLUE, 30.0: GREEN}
    for c in (10.0, 20.0, 30.0):
        sub = df[(df.param == "c") & (abs(df.c - c) < 1e-9)].iloc[0]
        draw_arc(ax, sub.cx, sub.cy, sub.R, sub.x1, sub.x2, colors[c],
                 label="c=%g kPa (F=%.3f)" % (c, sub.Fs))
        ax.annotate("O(%0.1f, %0.1f)" % (sub.cx, sub.cy),
                    xy=(sub.cx, sub.cy),
                    xytext=(sub.cx - 3.2, sub.cy + 0.8), fontsize=8.5,
                    color=colors[c],
                    arrowprops=dict(arrowstyle="->", color=colors[c], lw=0.9))
    ax.set_xlim(-3.0, L + 3.5)
    ax.set_ylim(-4.0, H + 3.0)
    ax.set_aspect("equal")
    ax.set_xlabel("水平距离 x/m", fontsize=10)
    ax.set_ylabel("高程 y/m", fontsize=10)
    ax.set_title("不同黏聚力下最危险滑动面位置对比", fontsize=12)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_6_slipsurface_cohesion.png"),
                bbox_inches="tight")
    plt.close()
    print("saved fig6_6_slipsurface_cohesion.png")


def fig_tornado():
    idx = json.load(open(os.path.join(RES, "ch6_sens_index.json"),
                         encoding="utf-8"))
    local = idx["local_20pct"]
    names = {"alpha": "坡角 α", "H": "坡高 H", "c": "黏聚力 c",
             "phi": "内摩擦角 φ"}
    items = sorted([(names[k], local[k]["dF_rel"]) for k in local],
                   key=lambda t: t[1])
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=300)
    cols = [GREEN, BLUE, ORANGE, RED]
    bars = ax.barh(labels, vals, color=cols, height=0.55, alpha=0.9)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 0.004, b.get_y() + b.get_height() / 2,
                "%.3f" % v, va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("参数变化±20%引起的安全系数相对变化 |ΔF|/F0", fontsize=10.5)
    ax.set_title("各参数局部敏感性对比（敏感性指数排序）", fontsize=12)
    ax.set_xlim(0, max(vals) * 1.22)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_7_tornado.png"), bbox_inches="tight")
    plt.close()
    print("saved fig6_7_tornado.png")


def fig_contour_alphaphi():
    d = np.load(os.path.join(RES, "ch6_2d_grid.npz"))
    A = d["alpha"]
    P = d["phi"]
    Z = d["Z_alpha_phi"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    lev = np.arange(0.8, 2.5 + 0.1, 0.1)
    cf = ax.contourf(A, P, Z.T, levels=lev, cmap="YlOrRd", extend="both")
    cs = ax.contour(A, P, Z.T, levels=lev, colors="k", linewidths=0.4,
                    alpha=0.55)
    ax.clabel(cs, levels=lev[::2], fmt="%.1f", fontsize=7.5)
    cr = ax.contour(A, P, Z.T, levels=[1.0], colors=GREEN, linewidths=2.2)
    ax.clabel(cr, levels=[1.0], fmt="F=1.0", fontsize=10, colors=GREEN)
    ax.plot(45.0, 20.0, "s", color=BLUE, ms=8, zorder=6)
    ax.annotate("基准工况", xy=(45.0, 20.0), xytext=(47.5, 17.5),
                fontsize=9.5, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax.set_xlabel("坡角 α/(°)", fontsize=11)
    ax.set_ylabel("内摩擦角 φ/(°)", fontsize=11)
    ax.set_title("坡角与内摩擦角耦合作用下安全系数等值线", fontsize=12)
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("安全系数 F", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_8_contour_alphaphi.png"),
                bbox_inches="tight")
    plt.close()
    print("saved fig6_8_contour_alphaphi.png")


def fig_contour_cphi():
    d = np.load(os.path.join(RES, "ch6_2d_grid.npz"))
    C = d["c"]
    P = d["phi_cp"]
    Z = d["Z_c_phi"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=300)
    lev = np.arange(0.2, 2.6 + 0.2, 0.2)
    cf = ax.contourf(C, P, Z.T, levels=lev, cmap="YlGnBu", extend="both")
    cs = ax.contour(C, P, Z.T, levels=lev, colors="k", linewidths=0.4,
                    alpha=0.55)
    ax.clabel(cs, levels=lev[::2], fmt="%.1f", fontsize=7.5)
    cr = ax.contour(C, P, Z.T, levels=[1.0], colors=RED, linewidths=2.2)
    ax.clabel(cr, levels=[1.0], fmt="F=1.0", fontsize=10, colors=RED)
    ax.plot(20.0, 20.0, "s", color=BLUE, ms=8, zorder=6)
    ax.annotate("基准工况", xy=(20.0, 20.0), xytext=(22.5, 15.5),
                fontsize=9.5, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))
    ax.set_xlabel("黏聚力 c/kPa", fontsize=11)
    ax.set_ylabel("内摩擦角 φ/(°)", fontsize=11)
    ax.set_title("黏聚力与内摩擦角耦合作用下安全系数等值线", fontsize=12)
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("安全系数 F", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig6_9_contour_cphi.png"),
                bbox_inches="tight")
    plt.close()
    print("saved fig6_9_contour_cphi.png")


if __name__ == "__main__":
    fig_alpha()
    fig_height()
    fig_cohesion()
    fig_friction()
    fig_slipsurface_alpha()
    fig_slipsurface_cohesion()
    fig_tornado()
    fig_contour_alphaphi()
    fig_contour_cphi()
    print("all figures done")
