# slope-IGWO

改进灰狼优化算法（IGWO）耦合极限平衡法的边坡稳定性评价 —— 代码与数据仓库。

本仓库对应论文《改进灰狼优化算法耦合极限平衡法的边坡稳定性评价》的全部可复现材料，包含 MATLAB/Python 源代码、23 个标准测试函数、边坡算例参数，以及消融、扩展对比、敏感性、可靠度实验脚本与结果数据。

## 目录结构

```
slope-IGWO/
├── 第3章_IGWO算法/代码/第三章基准实验/   # IGWO 及对照组算法 + 基准测试脚本
│   ├── GWO.m  IGWO.m  GWO_N.m  GWO_DE.m   # 灰狼算法（原版/改进/两个消融变体）
│   ├── CGWO.m  SMA.m  HHO.m               # 混沌灰狼/黏菌/哈里斯鹰（扩展对照组）
│   ├── PSO.m  RealGA.m                    # 粒子群 / 实数编码遗传算法
│   ├── Get_Functions_details.m            # 23 个标准测试函数
│   ├── run_benchmark.m                    # 主基准实验（GWO/IGWO/PSO/GA，30 次）
│   ├── run_ablation.m                     # 消融实验（GWO/GWO-N/GWO-DE/IGWO）
│   ├── run_extended_comparison.m          # 扩展对比（CGWO/SMA/HHO）
│   └── 算法3-1_IGWO伪代码.txt
├── 第5章_工程实例验证/代码/               # Bishop 条分 + 滑面寻优（MATLAB/Python）
│   ├── bishop_fs.m  optimize_ch5.m  ch5_cases.m  run_ch5_all.m  ref_exhaustive.m
├── 第6章_敏感性分析/代码/                 # 敏感性 + 可靠度分析（Python）
│   ├── slope_utils.py  run_sensitivity.py  run_grid2d.py  run_extra.py  gen_figures_ch6.py
├── 审稿整改实验/                          # 消融/扩展对比/λ敏感性/可靠度/分层实验
│   ├── run_experiments.py                 # Python 算法库：23函数定义、SMA/HHO、可靠度/分层工具
│   ├── run_experiments_v2.py              # Python 算法库：GWO/GWO-N/GWO-DE/IGWO/CGWO
│   ├── run_slope_and_full_ablation.py     # 边坡消融、五算法扩展、λ敏感性、完整23函数消融
│   ├── run_reliability.py                 # Monte Carlo 可靠度分析（对应表21）
│   ├── run_30runs.py  run_missing_gwo.py  # 30次基准/补充消融数据
│   ├── gen_revision_figures.py  gen_slope_convergence.py
│   ├── results_30runs.json  slope_and_full_results.json  missing_gwo.json  reliability_results.json
│   └── 图5~图7、图13（png/eps）
└── README.md
```

## 运行环境

- 算法主体：MATLAB R2025b
- 敏感性/可靠度/扩展实验：Python 3.12（NumPy）
- 硬件：Intel Core i7-1260P（12 核 16 线程，2.50 GHz），32 GB 内存，Windows 11（64 位）

## 复现步骤

1. 基准测试（第 3 章，23 函数 × GWO/IGWO/PSO/GA，各 30 次）：在 MATLAB 中运行 `第3章_IGWO算法/代码/第三章基准实验/run_benchmark.m`。
2. 消融实验（GWO / GWO-N / GWO-DE / IGWO）：基准函数运行 `run_ablation.m`；边坡算例运行 `python 审稿整改实验/run_slope_and_full_ablation.py`。
3. 扩展对比（CGWO / SMA / HHO）：基准函数运行 `run_extended_comparison.m`；边坡算例运行 `python 审稿整改实验/run_slope_and_full_ablation.py`。
4. 敏感性分析：运行 `python 第6章_敏感性分析/代码/run_sensitivity.py`。
5. 可靠度分析（表 21）：运行 `python 审稿整改实验/run_reliability.py`。

## 提交前需补充

- 代码仓库：[https://github.com/wuqinhua9125/slope-IGWO](https://github.com/wuqinhua9125/slope-IGWO)（已同步写入正文 Data availability 声明）。
- 若期刊要求，可将作者信息、基金号、致谢等内容补充到正文末的声明部分。

## 引用

如使用本代码，请引用对应论文（投稿后补充 DOI/文献信息）。

