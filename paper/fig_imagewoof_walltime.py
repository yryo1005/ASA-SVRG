"""
図3（ImageWoof・ResNet18（LayerNorm）・ミニバッチ128，横軸は実時間）を作るモジュール．

`results/imagewoof/bs128_lr0.001_lambda0.0005` の5手法 × 5シードについて，(A) 学習損失，(B) テスト精度，(C) 近似誤差を
横に3つ並べ，凡例を共有する．横軸は評価点ごとの `elapsed_time`（テスト精度の評価と，近似誤差を求めるためだけの全勾配の
時間を含まない）の5シードの平均である．予算は #grad/N ≤ 200 とし，近似誤差は #grad/N = 4 から描く．
通常は `paper/make_figures.py` から呼ぶ．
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する
import paper_figure_style as fs  # noqa: E402  論文用の図の寸法と字の大きさ

N_TRAIN = 9025
BUDGET = 200.0
APPROX_X_MIN = 4.0
RED, LIGHT_RED, BLUE, ORANGE, GREEN = "#d62728", "#f4a3a3", "#1f77b4", "#ff7f0e", "#2ca02c"
# 図の系列．順序と見た目は図B-5・B-6 と同じ
# (results/imagewoof/bs128_lr0.001_lambda0.0005 の下の手法のディレクトリ名, 表示名, 色, 線幅, 線種)
SERIES = [("ASA-SVRG_continue", "ASA-SVRG (continue)", RED, 2.0, "-"),
          ("ASA-SVRG_reset", "ASA-SVRG (reset)", LIGHT_RED, 1.8, "--"),
          ("NFG-SVRG_final", "NFG-SVRG", BLUE, 1.5, "-"),
          ("SVRG_final", "SVRG", ORANGE, 1.5, "-"),
          ("SGD", "SGD", GREEN, 1.5, "-")]
APPROX_LABELS = ("ASA-SVRG (continue)", "ASA-SVRG (reset)", "NFG-SVRG")


def load_runs(pattern: str) -> list:
    """
    概要: パターンに一致する1つの条件のディレクトリから，全シードの `log.json` を読む．
    引数: pattern (str)．条件のディレクトリの glob パターン．
    戻り値: runs (list of dict)．シードの順のログ．各ログは指標名からリストへの辞書．
    """
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise RuntimeError(f"ディレクトリが1つに定まりません: {pattern} -> {found}")
    paths = sorted(glob.glob(os.path.join(found[0], "*", "log.json")))
    return [json.load(open(p, encoding="utf-8")) for p in paths]


def curve(runs: list, key: str, x_min: float) -> tuple:
    """
    概要: 予算までの評価点について，横軸（実時間の5シードの平均）と，指標の平均・標準誤差（ddof=1）を返す．
    引数: runs (list of dict)．key (str)．指標名．x_min (float)．描き始める $ \\#\\mathrm{grad}/N $．
    戻り値: (t, mean, se) の組．各要素は numpy.ndarray，形状 (評価点の数,)．
    """
    length = min(len(r[key]) for r in runs)
    grad = grad_per_n(runs[0]["oracle_calls"][:length], N_TRAIN)
    times = np.array([r["elapsed_time"][:length] for r in runs], dtype=np.float64)
    values = np.array([r[key][:length] for r in runs], dtype=np.float64)
    mask = (grad >= x_min - 1e-9) & (grad <= BUDGET + 1e-9)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
    return times.mean(axis=0)[mask], values.mean(axis=0)[mask], se[mask]


def make_walltime_figure(result_dir: str, out_dir: str, name: str) -> str:
    """
    概要: 横軸を実時間とした図3 を PDF と PNG で保存する．
    引数: `results/imagewoof/bs128_lr0.001_lambda0.0005`．out_dir (str)．保存先．name (str)．ファイル名（拡張子なし）．
    戻り値: name (str)．
    """
    data = {label: load_runs(os.path.join(result_dir, pat)) for pat, label, *_ in SERIES}
    fig, axes = plt.subplots(1, 3, figsize=fs.figsize((12.0, 3.4)))
    panels = [("train_loss", "Training loss", 0.0, True), ("test_accuracy", "Test accuracy", 0.0, False),
              ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, True)]
    for ax, (key, ylabel, x_min, log_scale), tag in zip(axes, panels, "ABC"):
        for _, label, color, width, style in SERIES:
            if key == "approx_error" and label not in APPROX_LABELS:
                continue
            t, mean, se = curve(data[label], key, x_min)
            lower = np.maximum(mean - se, 1e-300) if log_scale else mean - se
            z = {RED: 4, LIGHT_RED: 3}.get(color, 2)
            ax.plot(t, mean, color=color, lw=fs.line_width(width), ls=style, zorder=z)
            ax.fill_between(t, lower, mean + se, color=color, alpha=0.18, lw=0, zorder=z - 1)
        if log_scale:
            ax.set_yscale("log")
        ax.set_xlabel("Wall-clock time [s]")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({tag})", fontsize=fs.title_size())
        ax.grid(True, alpha=0.5)
    handles = [Line2D([], [], color=c, lw=fs.line_width(w), ls=st, label=n) for _, n, c, w, st in SERIES]
    fs.legend(fig, handles, dict(ncol=len(handles), fontsize=9, handlelength=2.5), 0.91)
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=200)
    plt.close(fig)
    return name
