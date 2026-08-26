# -*- coding: utf-8 -*-
"""Generate figures & equations for Chapter 4 (IGWO-LEM coupling model)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Arc, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "图片")
EQ = os.path.join(FIG, "eq")
os.makedirs(EQ, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

BLUE = "#2f6fb2"
RED = "#c43a2b"
GREEN = "#2f9e5f"
ORANGE = "#c07a1f"


def render_eq(fname, expr, fs=16):
    fig = plt.figure(figsize=(0.1, 0.1), dpi=300)
    t = fig.text(0, 0, expr, fontsize=fs)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    w, h = bbox.width / fig.dpi, bbox.height / fig.dpi
    plt.close(fig)

    fig = plt.figure(figsize=(w + 0.12, h + 0.10), dpi=300)
    fig.text(0.5, 0.5, expr, fontsize=fs, ha="center", va="center")
    fig.savefig(os.path.join(EQ, fname), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def gen_equations():
    eqs = {
        "eq4_1.png": r"$(x-x_c)^2+(y-y_c)^2=R^2$",
        "eq4_2.png": r"$\Omega=\left\{X:\ x_i^{L}\leq x_i\leq x_i^{U},\ i=1,2,\cdots,n\right\}$",
        "eq4_3.png": r"$F_s=\dfrac{\sum_{i=1}^{n}\dfrac{c_i'b_i+(W_i-u_ib_i)\tan\varphi_i'}{m_{\theta i}}}{\sum_{i=1}^{n}W_i\sin\theta_i}$",
        "eq4_4.png": r"$m_{\theta i}=\cos\theta_i\left(1+\dfrac{\tan\theta_i\tan\varphi_i'}{F_s}\right)$",
        "eq4_5.png": r"$\delta=\dfrac{\left|F_s^{(k+1)}-F_s^{(k)}\right|}{F_s^{(k)}}\leq\varepsilon$",
        "eq4_6.png": r"$\min_{X\in\Omega}F(X)=F_s(X)+P(X)$",
        "eq4_7.png": r"$P(X)=\lambda\sum_{j=1}^{m}\left[\max\left(0,\ g_j(X)\right)\right]^2$",
    }
    for name, expr in eqs.items():
        render_eq(name, expr)


def fig_slope_schematic():
    """Fig 4-1: slope geometry + circular slip surface + slices."""
    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=300)
    ax.set_xlim(-1.2, 14.4)
    ax.set_ylim(-2.1, 10.2)
    ax.axis("off")
    ax.set_aspect("equal")

    # slope polygon
    slope = np.array([[0, 8], [5, 8], [12, 0], [0, 0], [0, 8]])
    ax.fill(slope[:, 0], slope[:, 1], color="#f2e7d5", ec="none")
    ax.plot(slope[:, 0], slope[:, 1], color="#5b4a32", lw=1.4)
    # foundation
    ax.fill([0, 13.2, 13.2, 0], [-1.2, -1.2, 0, 0], color="#e4e4e4", ec="none")
    ax.plot([0, 13.2], [0, 0], color="#5b4a32", lw=1.4)
    ax.text(12.6, 0.25, "地基", fontsize=10, color="#555555")

    # slip circle
    xc, yc, R = 9.4925, 4.8684, 5.477
    theta = np.linspace(np.deg2rad(145.1), np.deg2rad(297.25), 400)
    xs = xc + R * np.cos(theta)
    ys = yc + R * np.sin(theta)
    ax.plot(xs, ys, color=RED, lw=2.4)
    ax.plot(xc, yc, "o", ms=5, color=BLUE, zorder=5)
    ax.annotate("", xy=(12, 0), xytext=(xc, yc),
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.2, ls="--"))
    ax.text(xc + 0.28, yc + 0.45, "O($x_c$,$y_c$)", fontsize=11, color=BLUE)
    ax.text((xc + 12) / 2 + 0.25, (yc + 0) / 2 + 0.32, "$R$", fontsize=12,
            color=BLUE)

    # slices (vertical lines from arc up to surface)
    def arc_y(x):
        d2 = R ** 2 - (x - xc) ** 2
        return yc - np.sqrt(np.maximum(d2, 0))

    def surf_y(x):
        if x <= 5:
            return 8.0
        if x <= 12:
            return 8.0 - (x - 5.0) * 8.0 / 7.0
        return 0.0

    slice_x = np.arange(6.0, 12.0, 1.0)
    for sx in slice_x:
        ax.plot([sx, sx], [arc_y(sx), surf_y(sx)], color="#b07a2f", lw=1.0,
                alpha=0.65, zorder=3)
        if abs(sx - 8.0) < 0.01:
            ax.plot([sx, sx], [arc_y(sx), surf_y(sx)], color=ORANGE, lw=2.2,
                    alpha=0.95, zorder=4)

    # sliding mass shading
    xf = np.linspace(5.0, 12.0, 300)
    yf_surf = np.array([surf_y(x) for x in xf])
    yf_arc = np.array([arc_y(x) for x in xf])
    ax.fill_between(xf, yf_arc, yf_surf, color=RED, alpha=0.10, zorder=2)

    # geometry labels
    ax.annotate("坡顶", xy=(0.25, 8.25), fontsize=11)
    ax.annotate("坡面", xy=(7.6, 5.6), fontsize=11, color="#5b4a32")
    ax.annotate("坡脚", xy=(12.15, 0.35), fontsize=11)
    ax.annotate("滑入点 A", xy=(5, 8.35), fontsize=10.5, color=RED, ha="center")
    ax.annotate("滑出点 B", xy=(12, -0.45), fontsize=10.5, color=RED, ha="center")
    ax.text(10.5, -1.75, "滑面（圆弧）", fontsize=10.5, color=RED, ha="center")
    ax.text(6.2, 2.35, "滑体", fontsize=10, color=RED, alpha=0.8)

    # height H
    ax.annotate("", xy=(-0.85, 0), xytext=(-0.85, 8),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.2))
    ax.text(-1.1, 4.0, "$H$", fontsize=12, rotation=90, va="center")
    # slope angle beta
    ang = np.degrees(np.arctan2(8, 7))
    arc = Arc((12, 0), 2.6, 2.6, theta1=180, theta2=180 - ang,
              color="black", lw=1.2)
    ax.add_patch(arc)
    ax.text(11.0, 0.45, r"$\beta$", fontsize=12)
    # slice width label
    ax.annotate("土条", xy=(8.5, 3.7), fontsize=10, color=ORANGE)
    ax.annotate("", xy=(8.0, 3.35), xytext=(9.0, 3.55),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0))

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(5)_边坡计算模型与滑弧参数.png"))
    plt.close(fig)


def fig_slice_forces():
    """Fig 4-2: Bishop slice force diagram."""
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=300)
    ax.set_xlim(-1.6, 5.6)
    ax.set_ylim(-1.9, 4.6)
    ax.axis("off")
    ax.set_aspect("equal")

    # slice polygon: slanted base, near-horizontal top, vertical sides
    base_pts = np.array([(0.4, -0.2), (2.6, -0.9)])
    top_pts = np.array([(0.9, 2.9), (3.1, 2.2)])
    poly = np.array([[0.4, -0.2], [2.6, -0.9], [3.1, 2.2], [0.9, 2.9]])
    ax.add_patch(Polygon(poly, closed=True, fc="#f2e7d5", ec="#5b4a32", lw=1.4))
    # base line emphasis
    ax.plot(base_pts[:, 0], base_pts[:, 1], color=BLUE, lw=2.2)
    # neighbors (light dashed)
    ax.plot([-0.4, 0.1], [-0.1, 2.6], color="#b0b0b0", lw=1.0, ls="--")
    ax.plot([3.0, 3.5], [-0.95, 2.0], color="#b0b0b0", lw=1.0, ls="--")

    # geometry labels
    mid = ((0.4 + 2.6) / 2, (-0.2 - 0.9) / 2)
    ang = np.degrees(np.arctan2(-0.7, 2.2))
    # theta angle
    arc = Arc((0.4, -0.2), 1.1, 1.1, theta1=0, theta2=ang, color="black", lw=1.1)
    ax.add_patch(arc)
    ax.text(0.92, -0.34, r"$\theta_i$", fontsize=11)
    # base width b_i and length l_i
    ax.annotate("", xy=(0.4, -1.25), xytext=(2.6, -1.95),
                arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.0))
    ax.text(1.5, -1.85, "$b_i$", fontsize=11, ha="center")
    ax.text(1.72, -1.02, "$l_i$", fontsize=11, color=BLUE, ha="center")
    # height h_i
    ax.annotate("", xy=(-1.25, -0.2), xytext=(-1.25, 2.9),
                arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.0))
    ax.text(-1.48, 1.35, "$h_i$", fontsize=11, rotation=90, va="center")

    # forces
    def force(x, y, dx, dy, label, lx=0.18, ly=0.18, color="black", fs=11):
        ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy),
                                     arrowstyle="-|>", mutation_scale=16,
                                     color=color, lw=1.6))
        ax.text(x + dx / 2 + lx, y + dy / 2 + ly, label, fontsize=fs, color=color)

    # centroid
    cx, cy = 1.75, 1.0
    ax.plot(cx, cy, "+", ms=8, color="#333333", zorder=6)
    # W: weight, vertical down
    force(cx, cy, 0, -1.25, "$W_i$", lx=0.16, ly=-0.34)
    # base midpoint, normal & shear
    bx, by = 1.5, -0.55
    nx, ny = np.sin(np.radians(ang)), np.cos(np.radians(ang))
    force(bx, by, nx * 1.1, ny * 1.1, "$N_i$", lx=0.12, ly=0.26, color=BLUE)
    tx, ty = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    force(bx, by, -tx * 1.05, -ty * 1.05, "$T_i$", lx=-0.5, ly=-0.2, color=RED)
    # pore pressure normal upward
    force(bx, by, nx * 0.58, ny * 0.58, "$u_il_i$", lx=-0.46, ly=0.12,
          color=GREEN)

    ax.text(3.9, 3.6, "土条 i", fontsize=12, ha="center")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(6)_土条受力分析.png"))
    plt.close(fig)


def fig_coupling_flowchart():
    """Fig 4-3: IGWO-Bishop coupling computation flowchart."""
    fig, ax = plt.subplots(figsize=(8.4, 10.8), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 20.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec=BLUE, fs=9.5, bold=False,
            rounded=False):
        bstyle = "round,pad=0.06" if rounded else "square,pad=0.06"
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=bstyle,
                           fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def diamond(x, y, w, h, text, fc="#fdf3e3", ec=ORANGE):
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2, text=None, tx=0, ty=0, style="-|>", color="black"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=8.5,
                    color="#555555", ha="center", va="center")

    # main chain
    box(6, 19.6, 1.9, 0.72, "开始", fc="#dcecdc", ec=GREEN, bold=True, rounded=True)
    box(6, 18.25, 7.6, 0.95, "输入边坡几何、土体参数\n设定搜索域 Ω 与约束条件", fc="#eef3fb")
    box(6, 16.8, 7.2, 0.95, "初始化 IGWO 种群（N 个个体，\nX=[$x_c$,$y_c$,$R$] 边界内随机生成）", fc="#eef3fb")
    box(6, 15.35, 7.4, 0.95, "生成候选圆弧滑面，\n确定滑入点、滑出点", fc="#eef3fb")

    # Bishop module (side container)
    bx, by, bw, bh = 10.6, 12.1, 4.6, 4.9
    ax.add_patch(FancyBboxPatch((bx - bw / 2, by - bh / 2), bw, bh,
                                boxstyle="round,pad=0.06", fc="#f5fbf5",
                                ec=GREEN, lw=1.5, ls="--"))
    ax.text(bx, by + bh / 2 - 0.32, "Bishop 极限平衡评价模块", fontsize=9.5,
            color=GREEN, ha="center", fontweight="bold")
    box(bx, by + 1.55, 4.2, 0.85, "划分土条，计算\n$W_i$、$\\theta_i$、$u_i$", fc="#f5fbf5", ec=GREEN)
    box(bx, by, 4.2, 0.95, "迭代求解 $F_s$\n（式 4-3、4-4）", fc="#f5fbf5", ec=GREEN)
    diamond(bx, by - 1.55, 3.0, 1.25, "$|F_s^{(k+1)}-F_s^{(k)}|$\n$\\leq\\varepsilon$ ？", fc="#eef7ee", ec=GREEN)
    # inner iteration: 否 -> back to Fs solving
    arrow(bx - 1.5, by - 1.55, bx - 2.4, by - 1.55, text="否", tx=-0.28,
          ty=0.12, style="-")
    arrow(bx - 2.4, by - 1.55, bx - 2.4, by, style="-")
    arrow(bx - 2.4, by, bx - 2.1, by)
    # chain inside module
    arrow(bx, by + 1.55 - 0.425, bx, by + 0.475)
    arrow(bx, by - 0.475, bx, by - 0.925)

    # link from slip generation to bishop module
    arrow(9.7, 15.35, 10.6, 15.35, style="-")
    arrow(10.6, 15.35, 10.6, 14.08, text="滑面", tx=0.42, ty=0.15)
    # bishop output back to main chain
    arrow(bx, by - 2.18, 9.4, 10.3, text="返回 $F_s$", tx=1.2, ty=0.35)

    # fitness
    box(6, 9.95, 6.8, 0.95, "计算适应度 $F(X)=F_s(X)+P(X)$", fc="#fbeaea", ec=RED)
    box(6, 8.45, 7.6, 0.95, "确定 $\\alpha$、$\\beta$、$\\delta$ 狼；\n更新非线性收敛因子 $a$（式 3-7）", fc="#eef3fb")
    box(6, 6.95, 7.6, 0.95, "更新灰狼位置（式 3-1~3-5）", fc="#eef3fb")
    box(6, 5.45, 7.2, 0.95, "迭代后期执行 DE 变异\n（式 3-8~3-10）", fc="#fbeaea", ec=RED)
    diamond(6, 3.85, 3.2, 1.3, "是否满足终止条件\n（$t\\geq T$）？")

    box(6, 2.2, 7.4, 0.95, "输出最优滑面、安全系数与\n抗剪参数；统计 30 次独立运行", fc="#dcecdc", ec=GREEN)
    box(6, 0.7, 1.9, 0.72, "结束", fc="#dcecdc", ec=GREEN, bold=True, rounded=True)

    # main vertical chain
    arrow(6, 19.24, 6, 18.72)
    arrow(6, 17.78, 6, 17.28)
    arrow(6, 16.33, 6, 15.83)
    arrow(6, 14.88, 6, 10.43)
    arrow(6, 9.48, 6, 8.93)
    arrow(6, 7.98, 6, 7.43)
    arrow(6, 6.48, 6, 5.93)
    arrow(6, 4.98, 6, 4.5)
    arrow(6, 3.2, 6, 2.68, text="是", tx=0.32, ty=0.12)
    arrow(6, 1.73, 6, 1.06)
    # loop back
    arrow(4.4, 3.85, 1.6, 3.85, text="否", tx=-0.3, ty=0.1, style="-")
    arrow(1.6, 3.85, 1.6, 9.95, style="-")
    arrow(1.6, 9.95, 2.6, 9.95)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(7)_IGWO_Bishop耦合流程图.png"))
    plt.close(fig)


if __name__ == "__main__":
    gen_equations()
    fig_slope_schematic()
    fig_slice_forces()
    fig_coupling_flowchart()
    print("eq files:", sorted(os.listdir(EQ)))
    print("fig files:", sorted(os.listdir(FIG)))
