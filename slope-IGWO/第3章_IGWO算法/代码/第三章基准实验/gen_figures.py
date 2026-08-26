# -*- coding: utf-8 -*-
"""Generate all figures for Chapter 3."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.ticker import FuncFormatter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "数据")
FIG = os.path.join(ROOT, "图片")
EQ = os.path.join(FIG, "eq")
os.makedirs(EQ, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

FUNC_CN = {
    "F1": "Sphere函数", "F2": "Schwefel2.22函数", "F3": "Schwefel1.2函数",
    "F4": "Schwefel2.21函数", "F5": "Rosenbrock函数", "F6": "Step函数",
    "F7": "Quartic函数", "F8": "Schwefel函数", "F9": "Rastrigin函数",
    "F10": "Ackley函数", "F11": "Griewank函数", "F12": "惩罚函数1",
    "F13": "惩罚函数2", "F14": "Foxholes函数", "F15": "Kowalik函数",
    "F16": "六峰驼背函数", "F17": "Branin函数", "F18": "Goldstein-Price函数",
    "F19": "Hartman3函数", "F20": "Hartman6函数", "F21": "Shekel5函数",
    "F22": "Shekel7函数", "F23": "Shekel10函数",
}
COLORS = {"GWO": "#2f6fb2", "PSO": "#2f9e5f", "GA": "#c07a1f", "IGWO": "#c43a2b"}


def fig_conv_factor():
    t = np.linspace(0, 1, 500)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(t, 2 - 2 * t, "-", lw=2.0, color="#2f6fb2", label="线性收敛因子 a(t)=2-2t/T")
    ax.plot(t, 2 - 2 * t ** 1.5, "--", lw=2.2, color="#c43a2b",
            label="非线性收敛因子 a(t)=2-2(t/T)$^{1.5}$")
    ax.axhline(1.0, color="gray", lw=0.8, ls=":")
    ax.text(0.015, 1.03, "a=1（勘探/开发分界）", fontsize=8.5, color="dimgray")
    ax.set_xlabel("迭代进度 t/T")
    ax.set_ylabel("收敛因子 a")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 2.15)
    ax.grid(alpha=0.35)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(1)_线性与非线性收敛因子对比.png"))
    plt.close(fig)


def fig_flowchart():
    fig, ax = plt.subplots(figsize=(7.2, 10.0), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 18)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#2f6fb2", fs=10, bold=False,
            rounded=False, style="round,pad=0.05"):
        bstyle = "round,pad=0.05" if rounded else "square,pad=0.05"
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle=bstyle, fc=fc, ec=ec, lw=1.4)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def diamond(x, y, w, h, text, fc="#fdf3e3", ec="#c07a1f"):
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.4))
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5)

    def arrow(x1, y1, x2, y2, text=None, tx=0, ty=0, style="-|>", color="black"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text,
                    fontsize=9, color="#555555", ha="center", va="center")

    # nodes
    box(6, 17.2, 1.8, 0.7, "开始", fc="#dcecdc", ec="#2f9e5f", bold=True, rounded=True)
    box(6, 15.7, 5.8, 0.9, "初始化参数（N、T、F、CR）\n与灰狼种群位置", fc="#eef3fb")
    box(6, 14.1, 6.2, 0.9, "计算个体适应度，确定 α、β、δ 狼", fc="#eef3fb")
    box(6, 12.5, 6.6, 0.9, "按式（3-7）更新非线性收敛因子 a", fc="#eef3fb")
    box(6, 10.9, 6.6, 0.9, "按式（3-1）~（3-5）更新灰狼位置", fc="#eef3fb")
    diamond(6, 9.15, 3.2, 1.3, "是否进入迭代后期\n（t ≥ T/2）？")
    box(8.7, 7.5, 4.4, 1.1, "DE/rand/1 变异 + 二项交叉\n贪心选择更新个体", fc="#fbeaea", ec="#c43a2b")
    box(6, 5.9, 6.4, 0.9, "重新确定 α、β、δ 狼", fc="#eef3fb")
    diamond(6, 4.2, 3.0, 1.3, "是否满足终止条件\n（t ≥ T）？")
    box(6, 2.6, 5.4, 0.9, "输出最优解 X*（α 狼位置）", fc="#dcecdc", ec="#2f9e5f")
    box(6, 1.1, 1.8, 0.7, "结束", fc="#dcecdc", ec="#2f9e5f", bold=True, rounded=True)

    # vertical chain
    arrow(6, 16.85, 6, 16.2)
    arrow(6, 15.25, 6, 14.55)
    arrow(6, 13.65, 6, 12.95)
    arrow(6, 12.05, 6, 11.35)
    arrow(6, 10.45, 6, 9.8)
    # DE stage: yes -> DE box, no -> update alpha
    arrow(7.6, 9.15, 6.55, 7.5, text="是", tx=0.55, ty=0.55)
    arrow(6, 8.5, 6, 6.35, text="否", tx=0.32, ty=0.15)
    arrow(8.7, 6.95, 6, 6.35)
    # termination check
    arrow(6, 5.45, 6, 4.85)
    arrow(6, 3.55, 6, 3.05, text="是", tx=0.32, ty=0.15)
    arrow(4.5, 4.2, 1.7, 4.2, text="否", tx=-0.45, ty=0.15, style="-")
    arrow(1.7, 4.2, 1.7, 12.5, style="-")
    arrow(1.7, 12.5, 2.7, 12.5)
    arrow(6, 2.15, 6, 1.45)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(2)_IGWO算法流程图.png"))
    plt.close(fig)


def fig_curves():
    df = pd.read_csv(os.path.join(RES, "curves.csv"))
    picks = ["F1", "F5", "F9", "F10", "F12", "F13"]

    def logfmt(x, pos):
        if x <= 0:
            return ""
        e = int(round(np.log10(x)))
        return f"$10^{{{e}}}$"

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.8), dpi=300)
    for ax, f in zip(axes.flat, picks):
        for alg in ["GWO", "PSO", "GA", "IGWO"]:
            sub = df[(df.Function == f) & (df.Algorithm == alg)]
            ax.semilogy(sub.Iteration, sub.Mean, lw=1.5, color=COLORS[alg], label=alg)
        ax.yaxis.set_major_formatter(FuncFormatter(logfmt))
        ax.set_title(f"{f}（{FUNC_CN[f]}）", fontsize=10)
        ax.set_xlabel("迭代次数", fontsize=9)
        ax.set_ylabel("最优适应度均值", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.35)
    axes[0, 0].legend(fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(3)_典型测试函数收敛曲线.png"))
    plt.close(fig)


def fig_boxplots():
    df = pd.read_csv(os.path.join(RES, "best_hist.csv"))
    algs = ["GWO", "PSO", "GA", "IGWO"]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4), dpi=300)
    panels = [("F1", "log"), ("F8", "lin"), ("F21", "lin")]
    for ax, (f, scale) in zip(axes, panels):
        sub = df[df.Function == f]
        data = []
        for alg in algs:
            v = sub[alg].values
            if scale == "log":
                v = np.log10(np.maximum(v, 1e-320))
            data.append(v)
        bp = ax.boxplot(data, tick_labels=algs, widths=0.55, patch_artist=True,
                        medianprops=dict(color="black", lw=1.3))
        for patch, alg in zip(bp["boxes"], algs):
            patch.set_facecolor(COLORS[alg])
            patch.set_alpha(0.55)
        ax.set_title(f"{f}（{FUNC_CN[f]}）", fontsize=10)
        ylab = "lg(最优值)" if scale == "log" else "最优值"
        ax.set_ylabel(ylab, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "图(4)_30次运行最优值箱线图.png"))
    plt.close(fig)


def render_eq(fname, expr, fs=15):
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
        "eq3_1.png": r"$a(t)=2-\dfrac{2t}{T}$",
        "eq3_2.png": r"$a(t)=2-2\left(\dfrac{t}{T}\right)^{1.5}$",
        "eq3_3.png": r"$A=2a\cdot r_1-a$",
        "eq3_4.png": r"$C=2\cdot r_2$",
        "eq3_5.png": r"$D_{\alpha}=|C_1\cdot X_{\alpha}(t)-X(t)|$",
        "eq3_6.png": r"$X_1=X_{\alpha}(t)-A_1\cdot D_{\alpha}$",
        "eq3_7.png": r"$X(t+1)=\dfrac{X_1+X_2+X_3}{3}$",
        "eq3_8.png": r"$v_i=x_{r_1}+F\cdot(x_{r_2}-x_{r_3})$",
        "eq3_9.png": r"$u_{i,j}=v_{i,j}\;\;(\mathrm{rand}\leq CR\ \mathrm{or}\ j=j_{rand});\quad u_{i,j}=x_{i,j}\;\;(\mathrm{otherwise})$",
        "eq3_10.png": r"$x_i(t+1)=u_i\;\;\mathrm{if}\;\; f(u_i)\leq f(x_i(t));\quad x_i(t+1)=x_i(t)\;\;\mathrm{otherwise}$",
        "eq3_11.png": r"$t=\dfrac{\bar{x}_1-\bar{x}_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}}$",
    }
    for name, expr in eqs.items():
        render_eq(name, expr)


if __name__ == "__main__":
    fig_conv_factor()
    fig_flowchart()
    fig_curves()
    fig_boxplots()
    gen_equations()
    print("figures done:", sorted(os.listdir(FIG)))
    print("eq files:", len(os.listdir(EQ)))
