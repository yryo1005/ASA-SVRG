"""
図B-1（a9a，MSE 損失）と図B-2（a9a，BCE 損失）を作るモジュール．

3つのグラフ（MSE は勾配のノルムの2乗，BCE は目的関数誤差．テスト精度．近似誤差）を横に並べ，凡例を共有する．
BCE の実線は random reshuffling，破線は独立一様サンプリングである．横軸は #grad/N で31まで，近似誤差は #grad/N = 4 から描く．
データは `results/a9a` である．通常は `paper/make_figures.py` から呼ぶ．
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する
import paper_figure_style as fs  # noqa: E402  論文用の図の寸法と字の大きさ

X_MAX = 31.0
APPROX_X_MIN = 4.0
GAP_Y_MIN = 1e-17
POSITIVE_FLOOR = 1e-300
SEEDS = [0, 1, 2, 3, 4]

RED, BLUE, ORANGE, GREEN = "#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"
# ASA-SVRG（reset）は薄い赤の破線で描く
LIGHT_RED = "#f4a3a3"

# (表示名, 実験, 損失, 手法のディレクトリ, inner_start, 色, 線幅, 線種)
# BCE は手法ごとに (random reshuffling, 一様サンプリング) の順に並べる．凡例を ncol=4 で列方向に埋めると，
# 1段目が random reshuffling，2段目が一様サンプリングになる（図1 と同じ）．
UNIFORM = "uniform_with_replacement"
# (表示名, サンプリング方式, 手法名, results/a9a/{損失}_{サンプリング方式}_eta{η} の下の手法のディレクトリ名, 色, 線幅, 線種)
BCE_SERIES = [
    ("ASA-SVRG (random reshuffling)", "random_reshuffle", "ASA_SVRG", "ASA-SVRG_reset", RED, 2.0, "-"),
    ("ASA-SVRG (uniform sampling)", UNIFORM, "ASA_SVRG", "ASA-SVRG_reset", RED, 2.0, "--"),
    ("NFG-SVRG (random reshuffling)", "random_reshuffle", "NFG_SVRG_random", "NFG-SVRG_random_reset", BLUE, 1.5, "-"),
    ("NFG-SVRG (uniform sampling)", UNIFORM, "NFG_SVRG_random", "NFG-SVRG_random_reset", BLUE, 1.5, "--"),
    ("SVRG (random reshuffling)", "random_reshuffle", "SVRG_random", "SVRG_random_reset", ORANGE, 1.5, "-"),
    ("SVRG (uniform sampling)", UNIFORM, "SVRG_random", "SVRG_random_reset", ORANGE, 1.5, "--"),
    ("SGD (random reshuffling)", "random_reshuffle", "SGD", "SGD", GREEN, 1.5, "-"),
    ("SGD (uniform sampling)", UNIFORM, "SGD", "SGD", GREEN, 1.5, "--"),
]
MSE_SERIES = [
    ("ASA-SVRG (continue)", "random_reshuffle", "ASA_SVRG", "ASA-SVRG_continue", RED, 2.0, "-"),
    ("ASA-SVRG (reset)", "random_reshuffle", "ASA_SVRG", "ASA-SVRG_reset", LIGHT_RED, 1.8, "--"),
    ("NFG-SVRG", "random_reshuffle", "NFG_SVRG", "NFG-SVRG_final", BLUE, 1.5, "-"),
    ("SVRG", "random_reshuffle", "SVRG", "SVRG_final", ORANGE, 1.5, "-"),
    ("SGD", "random_reshuffle", "SGD", "SGD", GREEN, 1.5, "-"),
]
PANELS = {
    "bce": [("objective_gap", r"$f(\mathbf{z}_s) - f(\mathbf{w}^*)$", 0.0, True),
            ("accuracy", "Test accuracy", 0.0, False),
            ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, True)],
    "mse": [("grad_norm_sq", r"$\|\nabla f(\mathbf{z}_s)\|^2$", 0.0, True),
            ("accuracy", "Test accuracy", 0.0, False),
            ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, True)],
}
# 近似誤差を描く手法（SVRG は全勾配を使うため恒等的に0，SGD は定義されない）
APPROX_METHODS = ("ASA_SVRG", "NFG_SVRG", "NFG_SVRG_random")


def load_runs(outputs_root: str, sampling: str, loss: str, method: str, label: str) -> list:
    """
    概要: 1つの条件の5シードのログを読み込む．
    引数: outputs_root (str)．`results`．sampling (str)．loss (str)．method (str)．手法名（使わない．系列の識別用）．
        label (str)．手法のディレクトリ名．
    戻り値: runs (list of dict)．各要素は x（#grad/N）と log．
    """
    pattern = os.path.join(outputs_root, "a9a", f"{loss}_{sampling}_eta*", label)
    dirs = sorted(glob.glob(pattern))
    if len(dirs) != 1:
        raise RuntimeError(f"条件のディレクトリが1つに定まりません: {pattern} -> {dirs}")
    runs = []
    for seed in SEEDS:
        run_dir = os.path.join(dirs[0], str(seed))
        log = json.load(open(os.path.join(run_dir, "log.json")))
        config = json.load(open(os.path.join(run_dir, "config.json")))
        x = grad_per_n(log["oracle_calls"], config["N_train"])
        runs.append({"x": x, "log": log, "config": config})
    return runs


def mean_and_se(runs: list, key: str, x_min: float, x_max: float):
    """
    概要: 全シードで共通の評価点について，指標の平均と標準誤差（ddof=1）を計算する．
    引数: runs (list of dict)．key (str)．x_min (float)，x_max (float)．
    戻り値: x, mean, se (numpy.ndarray)．
    """
    length = min(len(r["log"][key]) for r in runs)
    x = runs[0]["x"][:length]
    values = np.array([np.asarray(r["log"][key][:length], dtype=np.float64) for r in runs])
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
    mask = (x >= x_min - 1e-9) & (x <= x_max + 1e-9)
    return x[mask], mean[mask], se[mask]


def make_figure(outputs_root: str, loss: str, out_dir: str) -> str:
    """
    概要: 1つの損失の掲載用の図を作って保存する．
    引数: outputs_root (str)．loss (str)．"bce" または "mse"．out_dir (str)．
    戻り値: path (str)．PNG のパス．
    """
    series = BCE_SERIES if loss == "bce" else MSE_SERIES
    data = [(s, load_runs(outputs_root, s[1], loss, s[2], s[3])) for s in series]
    fig, axes = plt.subplots(1, 3, figsize=fs.figsize((12.0, 3.5)))
    for ax, (key, ylabel, x_min, log_scale), tag in zip(axes, PANELS[loss], "ABC"):
        for (name, _, method, _, color, width, style), runs in data:
            if key == "approx_error" and method not in APPROX_METHODS:
                continue
            x, mean, se = mean_and_se(runs, key, x_min, X_MAX)
            if log_scale:
                y_min = GAP_Y_MIN if key == "objective_gap" else POSITIVE_FLOOR
                lower, mean = np.maximum(mean - se, y_min), np.maximum(mean, y_min)
            else:
                lower = mean - se
            # ASA-SVRG の線と帯を他の手法より前面に描く（continue（赤）を最前面，reset（薄い赤）をその次）
            z = {"#d62728": 4, "#f4a3a3": 3}.get(color, 2)
            ax.plot(x, mean, color=color, lw=fs.line_width(width), ls=style, zorder=z)
            ax.fill_between(x, lower, mean + se, color=color, alpha=0.18, lw=0, zorder=z - 1)
        if log_scale:
            ax.set_yscale("log")
        if key == "objective_gap":
            ax.set_ylim(bottom=GAP_Y_MIN)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("#grad / N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({tag})", fontsize=fs.title_size())
        ax.grid(True, alpha=0.5)
    two_rows = loss == "bce"
    if two_rows and fs.is_paper():
        # 論文用：手法の色と，線種（サンプリング）を分けて1段の凡例にする
        handles = fs.sampling_handles([(n.split(" (")[0], c, w) for n, _, _, _, c, w, st in series if st == "-"])
    else:
        handles = [Line2D([], [], color=c, lw=fs.line_width(w), ls=st, label=n) for n, _, _, _, c, w, st in series]
    fs.legend(fig, handles, dict(ncol=4 if two_rows else len(handles), fontsize=9, columnspacing=1.5, handlelength=2.5),
              0.86 if two_rows else 0.90)
    name = f"e8_a9a_{loss}_xmax{X_MAX:g}"
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=200)
    plt.close(fig)
    return os.path.join(out_dir, name + ".png")
