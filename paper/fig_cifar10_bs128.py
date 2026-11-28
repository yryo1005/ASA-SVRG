"""
図2 と表VIII（CIFAR-10，AlexNet，LayerNorm，ミニバッチ128）を作るモジュール．

- 図：(A) 学習損失，(B) テスト精度，(C) 近似誤差を横に3つ並べ，凡例を共有する．
  手法は ASA-SVRG（continue），ASA-SVRG（reset，赤の破線），NFG-SVRG（final），SVRG（final），SGD．
  final では次の内側ループの初期値が最終点に一致するため，reset と continue は同一の計算である．
  横軸は予算 $ \\#\\mathrm{grad}/N \\le 90 $ までとする．
- 表：10構成と SGD について，予算での学習損失・テスト精度と，予算の後半の近似誤差の中央値を，
  5シードの平均 ± 標準誤差（ddof=1）で示す．

データは `results/cifar10/bs128_lr0.001_lambda0.0005/{手法}/{シード}` である（`sources`）．

使い方（リポジトリのルートで．通常は `paper/make_figures.py`，`paper/make_tables.py` から呼ぶ）:
    python paper/fig_cifar10_bs128.py . <保存先>
"""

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

BUDGET = 90.0
APPROX_X_MIN = 4.0
# 1エポック目の終了時の oracle_calls ÷ N（SGD は N，全勾配の手法は 4N，平均勾配の手法は 2N）
FIRST_EPOCH_CALLS = {"sgd": 1, "full": 4, "averaged": 2}


def sources(repo: str) -> dict:
    """
    概要: 各構成のログのディレクトリと手法の種類を返す．
    引数: repo (str)．リポジトリのルート．
    戻り値: table (dict)．{構成名: (ディレクトリ, 種類)}．種類は "sgd"，"full"，"averaged"．
        ディレクトリは `results/cifar10/bs128_lr0.001_lambda0.0005/{手法}`（`{seed}/log.json` を含む）．
    """
    base = os.path.join(repo, "results", "cifar10", "bs128_lr0.001_lambda0.0005")
    labels = {
        "SGD": ("SGD", "sgd"),
        "SVRG(random, reset)": ("SVRG_random_reset", "full"),
        "SVRG(random, continue)": ("SVRG_random_continue", "full"),
        "SVRG(final)": ("SVRG_final", "full"),
        "SVRG(average, reset)": ("SVRG_average_reset", "full"),
        "SVRG(average, continue)": ("SVRG_average_continue", "full"),
        "NFG-SVRG(random, reset)": ("NFG-SVRG_random_reset", "averaged"),
        "NFG-SVRG(random, continue)": ("NFG-SVRG_random_continue", "averaged"),
        "NFG-SVRG(final)": ("NFG-SVRG_final", "averaged"),
        "ASA-SVRG(average, reset)": ("ASA-SVRG_reset", "averaged"),
        "ASA-SVRG(average, continue)": ("ASA-SVRG_continue", "averaged"),
    }
    return {name: (os.path.join(base, label), kind) for name, (label, kind) in labels.items()}


def load(cond_dir: str, kind: str) -> list:
    """
    概要: 1つの構成の全シードのログを読み込み，横軸 $ \\#\\mathrm{grad}/N $ を付ける．
    引数: cond_dir (str)．`{seed}/log.json` を含むディレクトリ．kind (str)．手法の種類．
    戻り値: runs (list of dict)．各要素は `log` (dict) と `x` (numpy.ndarray) を持つ．
    """
    runs = []
    for seed in sorted(os.listdir(cond_dir)):
        path = os.path.join(cond_dir, seed, "log.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            log = json.load(f)
        n = float(log["oracle_calls"][1]) / FIRST_EPOCH_CALLS[kind]
        runs.append({"log": log, "x": grad_per_n(log["oracle_calls"], n)})
    return runs


def mean_se(values) -> tuple:
    """
    概要: 平均と標準誤差（ddof=1）を返す．
    引数: values (array-like)．
    戻り値: (mean, se) の組．
    """
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def curve(runs: list, key: str, x_min: float) -> tuple:
    """
    概要: 予算までの評価点について，全シード共通の範囲で平均と標準誤差の曲線を返す．
    引数: runs (list of dict)．key (str)．x_min (float)．
    戻り値: (x, mean, se) の組．
    """
    length = min(len(r["log"][key]) for r in runs)
    x = runs[0]["x"][:length]
    values = np.array([np.asarray(r["log"][key][:length], dtype=np.float64) for r in runs])
    mask = (x >= x_min - 1e-9) & (x <= BUDGET + 1e-9)
    return x[mask], values.mean(axis=0)[mask], (values.std(axis=0, ddof=1) / np.sqrt(len(runs)))[mask]


# 図の手法（構成名，凡例の名前，色，線種，線幅）
FIG_METHODS = [("ASA-SVRG(average, continue)", "ASA-SVRG (continue)", "#d62728", "-", 2.0),
               ("ASA-SVRG(average, reset)", "ASA-SVRG (reset)", "#f4a3a3", "--", 1.8),
               ("NFG-SVRG(final)", "NFG-SVRG", "#1f77b4", "-", 1.5),
               ("SVRG(final)", "SVRG", "#ff7f0e", "-", 1.5),
               ("SGD", "SGD", "#2ca02c", "-", 1.5)]


def make_figure(src: dict, out_dir: str) -> None:
    """
    概要: (A) 学習損失，(B) テスト精度，(C) 近似誤差を横に並べ，凡例を共有した図を保存する．
    引数: src (dict)．`sources` の戻り値．out_dir (str)．
    戻り値: なし．
    """
    fig, axes = plt.subplots(1, 3, figsize=fs.figsize((12.0, 3.4)))
    panels = [("train_loss", "Training loss", 0.0, True), ("test_accuracy", "Test accuracy", 0.0, False),
              ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, True)]
    for ax, (key, ylabel, x_min, log_scale), tag in zip(axes, panels, "ABC"):
        for name, _, color, style, width in FIG_METHODS:
            cond, kind = src[name]
            if key == "approx_error" and kind != "averaged":
                continue
            x, mean, se = curve(load(cond, kind), key, x_min)
            lower = np.maximum(mean - se, 1e-300) if log_scale else mean - se
            # ASA-SVRG の線と帯を他の手法より前面に描く（continue（赤）を最前面，reset（薄い赤）をその次）
            z = {"#d62728": 4, "#f4a3a3": 3}.get(color, 2)
            ax.plot(x, mean, color=color, ls=style, lw=fs.line_width(width), zorder=z)
            ax.fill_between(x, lower, mean + se, color=color, alpha=0.18, lw=0, zorder=z - 1)
        if log_scale:
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("#grad / N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({tag})", fontsize=fs.title_size())
        ax.grid(True, alpha=0.5)
    handles = [Line2D([], [], color=c, ls=s, lw=fs.line_width(w), label=lab) for _, lab, c, s, w in FIG_METHODS]
    fs.legend(fig, handles, dict(ncol=len(handles), fontsize=9, handlelength=2.5), 0.91)
    fig.savefig(os.path.join(out_dir, "e2_cifar10_bs128.pdf"))
    fig.savefig(os.path.join(out_dir, "e2_cifar10_bs128.png"), dpi=200)
    plt.close(fig)


def budget_index(x: np.ndarray) -> int:
    """
    概要: $ \\#\\mathrm{grad}/N \\le $ 予算を満たす最後の評価点の添字を返す．
    引数: x (numpy.ndarray)．
    戻り値: index (int)．
    """
    return int(np.nonzero(x <= BUDGET + 1e-9)[0][-1])


def row_values(runs: list, kind: str) -> dict:
    """
    概要: 1つの構成について，予算での学習損失・テスト精度と，予算の後半（$ B/2 < \\#\\mathrm{grad}/N \\le B $）の
        近似誤差の中央値を，シードごとに求めて平均 ± 標準誤差にする．
    引数: runs (list of dict)．kind (str)．
    戻り値: values (dict)．`loss`，`acc`，`err`（いずれも (mean, se) または None），`n_seeds`．
    """
    loss, acc, err = [], [], []
    for r in runs:
        i = budget_index(r["x"])
        loss.append(r["log"]["train_loss"][i])
        acc.append(100.0 * r["log"]["test_accuracy"][i])
        if kind == "averaged":
            mask = (r["x"] > BUDGET / 2) & (r["x"] <= BUDGET + 1e-9)
            err.append(np.median(np.asarray(r["log"]["approx_error"], dtype=np.float64)[mask]))
    return {"loss": mean_se(loss), "acc": mean_se(acc), "err": mean_se(err) if err else None, "n_seeds": len(runs)}


# 表の行（構成名，スナップショット，初期化，対応する設定，英語の対応する設定）
TABLE_ROWS = [("SGD", "—", "—", "", ""),
              ("SVRG(random, reset)", "random", "reset", "Algorithm 1 通り", "Alg.~1"),
              ("SVRG(random, continue)", "random", "continue", "", ""),
              ("SVRG(final)", "final", "reset = continue", "SVRG 論文の実験（Option I）", "SVRG paper (Option I)"),
              ("SVRG(average, reset)", "average", "reset", "Prox-SVRG 相当", "Prox-SVRG$^{\\dagger}$"),
              ("SVRG(average, continue)", "average", "continue", "SVRG++ 相当", "SVRG++$^{\\dagger}$"),
              ("NFG-SVRG(random, reset)", "random", "reset", "Algorithm 2 通り", "Alg.~2"),
              ("NFG-SVRG(random, continue)", "random", "continue", "", ""),
              ("NFG-SVRG(final)", "final", "reset = continue", "NFG-SVRG 論文の実験", "NFG-SVRG paper"),
              ("ASA-SVRG(average, reset)", "average", "reset", "Algorithm 3 通り", "Alg.~3"),
              ("ASA-SVRG(average, continue)", "average", "continue", "提案の構成", "Proposed setting")]


def method_name(name: str) -> str:
    """
    概要: 構成名から手法名（括弧の前）を返す．
    引数: name (str)．
    戻り値: method (str)．
    """
    return name.split("(")[0]


