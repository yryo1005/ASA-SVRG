"""
図1（Mushroom，$ \\rho = 298.4 $）を作るモジュール．$ \\hat{r} $ と誤差床の計算の関数も含む．

- 図：(A) 目的関数誤差，(B) テスト精度，(C) 近似誤差を横に3つ並べ，凡例を共有する．実線は random reshuffling，
  破線は独立一様サンプリングである．手法は SGD，SVRG（random），NFG-SVRG（random），ASA-SVRG で，いずれも reset
  （$ {\\mathbf w}_{s}^{0} = {\\mathbf z}_{s} $，Algorithm どおり）である．(C) は NFG-SVRG と ASA-SVRG のみを描く．

試行は `mushroom_assets.load_runs`（`results/mushroom`）で読み込む．

使い方（リポジトリのルートで．通常は `paper/make_figures.py` から呼ぶ）:
    python paper/fig_mushroom.py results/mushroom experiments/mushroom/rho_sampling <保存先> [x_max]
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_figure_style as fs  # noqa: E402  論文用の図の寸法と字の大きさ
import mushroom_assets as pa  # noqa: E402

pa.METHODS = ["SGD", "SVRG", "NFG_SVRG", "SVRG_random", "NFG_SVRG_random", "ASA_SVRG"]

# 図に描く手法（ログのディレクトリ名，表示名，色，線幅）
FIG_METHODS = [("ASA_SVRG", "ASA-SVRG", "#d62728", 2.0),
               ("NFG_SVRG_random", "NFG-SVRG", "#1f77b4", 1.2),
               ("SVRG_random", "SVRG", "#ff7f0e", 1.5),
               ("SGD", "SGD", "#2ca02c", 1.5)]
SAMPLINGS = [("random_reshuffle", "random reshuffling", "-"),
             ("uniform_with_replacement", "uniform sampling", "--")]
GAP_Y_MIN = 1e-17
APPROX_X_MIN = 4.0


def rho_text(rho: float) -> str:
    """
    概要: ρ の表示用の文字列を返す．
    引数: rho (float)．
    戻り値: text (str)．
    """
    return "298.4" if rho > 100 else f"{rho:g}"


def make_final_figure(runs: list, rho: float, x_max: float, out_dir: str) -> None:
    """
    概要: 掲載用の図（ρ を1つに固定）を作る．3つのグラフを横に並べ，凡例を上に2段で置く．1段目は random reshuffling の4手法（実線），2段目は独立一様サンプリングの4手法（破線）である．
    引数: runs (list of dict)．rho (float)．x_max (float)．out_dir (str)．
    戻り値: なし．
    """
    fig, axes = plt.subplots(1, 3, figsize=fs.figsize((12.0, 3.5)))
    panels = [("objective_gap", r"$f(\mathbf{z}_s) - f(\mathbf{w}^*)$", 0.0, [m[0] for m in FIG_METHODS]),
              ("accuracy", "Test accuracy", 0.0, [m[0] for m in FIG_METHODS]),
              ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, ["NFG_SVRG_random", "ASA_SVRG"])]
    for ax, (key, ylabel, x_min, methods), tag in zip(axes, panels, "ABC"):
        for method, _, color, width in FIG_METHODS:
            if method not in methods:
                continue
            for sampling, _, style in SAMPLINGS:
                x, mean, se = pa.mean_and_se(pa.select_runs(runs, method, sampling, rho), key, x_min, x_max)
                if key == "accuracy":
                    lower = mean - se
                else:
                    y_min = GAP_Y_MIN if key == "objective_gap" else 1e-300
                    lower, mean = np.maximum(mean - se, y_min), np.maximum(mean, y_min)
                # ASA-SVRG（赤）の線と帯を他の手法より前面に描く
                z = 4 if color == "#d62728" else 2
                ax.plot(x, mean, color=color, lw=fs.line_width(width), ls=style, zorder=z)
                ax.fill_between(x, lower, mean + se, color=color, alpha=0.18, lw=0, zorder=z - 1)
        if key != "accuracy":
            ax.set_yscale("log")
        if key == "objective_gap":
            ax.set_ylim(bottom=GAP_Y_MIN)
        # 目盛りは整数の自動配置とする（(C) は #grad/N = 4 からのデータ）
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("#grad / N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({tag})", fontsize=fs.title_size())
        ax.grid(True, alpha=0.5)
    # ncol=4 の凡例は列方向に埋まるため，(rr, us) の組を列ごとに並べる（1段目 rr，2段目 us）
    if fs.is_paper():
        # 論文用：手法の色と，線種（サンプリング）を分けて1段の凡例にする
        handles = fs.sampling_handles([(name, color, width) for _, name, color, width in FIG_METHODS])
    else:
        handles = []
        for _, name, color, width in FIG_METHODS:
            handles.append(Line2D([], [], color=color, lw=width, ls="-", label=f"{name} (random reshuffling)"))
            handles.append(Line2D([], [], color=color, lw=width, ls="--", label=f"{name} (uniform sampling)"))
    fs.legend(fig, handles, dict(ncol=4, fontsize=9, columnspacing=1.5, handlelength=2.5), 0.86)
    name = f"e1_final_rho{rho_text(rho)}_xmax{x_max:g}"
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=200)
    plt.close(fig)


