# -*- coding: utf-8 -*-
"""Generate Chapter 5 figures from final_data.json."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "图片")
AUX = os.path.join(FIG, "辅助输出")
os.makedirs(FIG, exist_ok=True)
os.makedirs(AUX, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10

with open(os.path.join(ROOT, "数据", "final_data.json"), encoding="utf-8") as f:
    data = json.load(f)

CASES = data["cases"]
ALGOS = ["GWO", "IGWO", "PSO"]
COLORS = {"GWO": "#C0392B", "IGWO": "#1E8449", "PSO": "#2471A3"}
SHORT = {
    1: "算例1（c=2 kPa, φ=25°）",
    2: "算例2（c=5 kPa, φ=25°）",
    3: "算例3（c=5 kPa, φ=35°）",
    4: "算例4（c=10 kPa, φ=35°）",
}

def plot_profile(ax, cse, title, show_ref=True, show_algos=False, legend=False):
    prof = np.array(cse["profile"])
    ax.plot(prof[:, 0], prof[:, 1], "k-", linewidth=1.8)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("水平距离 x/m", fontsize=9)
    ax.set_ylabel("高程 y/m", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_aspect("equal", adjustable="box")
    if show_algos:
        for nm in ALGOS:
            arc = np.array(cse["algo"][nm]["arc"])
            ax.plot(arc[:, 0], arc[:, 1], color=COLORS[nm], linewidth=1.6,
                    label=nm, alpha=0.9)
    if show_ref:
        arc = np.array(cse["ref_arc"])
        ax.plot(arc[:, 0], arc[:, 1], "k--", linewidth=1.6, label="基准解", alpha=0.75)
    if legend:
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

# ---------------- fig 5-1: profiles + reference critical surface ----------------
fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4))
for k, ax in enumerate(axes.flat):
    cse = CASES[k]
    plot_profile(ax, cse, SHORT[k + 1])
    ax.annotate(f"基准解 F = {cse['ref_F']:.3f}",
                xy=(0.03, 0.92), xycoords="axes fraction", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.9))
fig.suptitle("标准算例边坡剖面与基准最危险滑动面", fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(AUX, "fig5_1_profiles.png"), dpi=300)
plt.close(fig)

# ---------------- fig 5-2: slip surface comparison ----------------
fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4))
for k, ax in enumerate(axes.flat):
    cse = CASES[k]
    plot_profile(ax, cse, SHORT[k + 1], show_ref=True, show_algos=True,
                 legend=(k == 0))
fig.suptitle("三种算法最危险滑动面搜索结果对比", fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "图(8)_三算法最危险滑动面对比.png"), dpi=300)
plt.close(fig)

# ---------------- fig 5-3: convergence curves ----------------
from scipy.io import loadmat
res = loadmat(os.path.join(ROOT, "数据", "ch5_results.mat"))

def get_curve(k, a):
    c = np.asarray(res["curves"][k, a])
    if c.dtype == object:
        c = np.asarray(c[0], dtype=float)
    return c

fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
for k, ax in enumerate(axes.flat):
    cse = CASES[k]
    ref = cse["ref_F"]
    for nm in ALGOS:
        a = ALGOS.index(nm)
        c = get_curve(k, a)
        ax.plot(np.arange(1, c.shape[0] + 1), c.mean(axis=1), color=COLORS[nm],
                linewidth=1.7, label=nm)
    ax.axhline(ref, color="k", linestyle="--", linewidth=1.0, alpha=0.55, label="基准解")
    ax.set_title(SHORT[k + 1], fontsize=10.5, fontweight="bold")
    ax.set_xlabel("迭代次数", fontsize=9)
    ax.set_ylabel("安全系数 F", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.45)
    if k == 0:
        ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
fig.suptitle("各算法平均收敛曲线对比（30次独立运行）", fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "图(9)_各算法收敛曲线对比.png"), dpi=300)
plt.close(fig)

# ---------------- fig 5-4: performance statistics (4 standard cases) ----------------
STD4 = CASES[:4]
avg_err = {nm: np.mean([abs(c["algo"][nm]["mean_err_pct"]) for c in STD4]) for nm in ALGOS}
avg_std = {nm: np.mean([c["algo"][nm]["std"] for c in STD4]) for nm in ALGOS}
avg_conv = {nm: np.mean([c["algo"][nm]["conv05"] for c in STD4]) for nm in ALGOS}

fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
bar_data = [
    (avg_err, "平均相对误差/%", "各算法平均相对误差对比"),
    (avg_std, "标准差", "各算法标准差对比（30次运行）"),
    (avg_conv, "平均收敛迭代次数", "达到基准解±0.5%精度所需迭代次数"),
]
for ax, (d, ylab, title) in zip(axes, bar_data):
    xs = np.arange(3)
    bars = ax.bar(xs, [d[nm] for nm in ALGOS], color=[COLORS[nm] for nm in ALGOS],
                  width=0.55, alpha=0.88)
    ax.set_xticks(xs)
    ax.set_xticklabels(ALGOS, fontsize=10)
    ax.set_ylabel(ylab, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45, axis="y")
    for bar, val in zip(bars, [d[nm] for nm in ALGOS]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.3f}" if ylab != "标准差" else f"{val:.4f}",
                ha="center", va="bottom", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(AUX, "fig5_4_performance.png"), dpi=300)
plt.close(fig)

# ---------------- fig 5-5: engineering case ----------------
cse = CASES[4]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7))
ax = axes[0]
plot_profile(ax, cse, "实际工程边坡剖面与滑动面对比", show_ref=True, show_algos=True, legend=True)
ax.annotate(f"基准解 F = {cse['ref_F']:.3f}",
            xy=(0.03, 0.9), xycoords="axes fraction", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.9))
ax = axes[1]
ref5 = cse["ref_F"]
ax.axhline(ref5, color="k", linestyle="--", linewidth=1.0, alpha=0.55, label="基准解")
for a, nm in enumerate(ALGOS):
    c = get_curve(4, a)
    ax.plot(np.arange(1, c.shape[0] + 1), c.mean(axis=1), color=COLORS[nm],
            linewidth=1.7, label=nm)
ax.set_title("实际工程边坡收敛曲线对比", fontsize=10.5, fontweight="bold")
ax.set_xlabel("迭代次数", fontsize=9)
ax.set_ylabel("安全系数 F", fontsize=9)
ax.grid(True, linestyle=":", alpha=0.45)
ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "图(10)_实际工程边坡验证.png"), dpi=300)
plt.close(fig)

print("figures saved to", FIG)
for fn in sorted(os.listdir(FIG)):
    if fn.startswith("fig5"):
        print(" ", fn)
