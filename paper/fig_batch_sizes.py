"""
図B-3〜B-6（CIFAR-10・ImageWoof，ミニバッチ32・512）と表IX・X（全てのミニバッチサイズ）を作るモジュール．

- 図：(A) 学習損失，(B) テスト精度，(C) 近似誤差を横に3つ並べ，凡例を共有する．手法は ASA-SVRG（continue，赤の実線），
  ASA-SVRG（reset，赤の破線），NFG-SVRG（final），SVRG（final），SGD．
- 表IX：予算でのテスト精度．表X：予算の後半の評価点の間のテスト精度の変化の平均．標準誤差は ddof=1．

データは `results/{cifar10,imagewoof}/bs{B}_lr0.001_lambda0.0005/{手法}/{シード}` である（`method_dir`）．

使い方（リポジトリのルートで．通常は `paper/make_figures.py`，`paper/make_tables.py` から呼ぶ）:
    python paper/fig_batch_sizes.py . <保存先>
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
import nonconvex_results as agg  # noqa: E402
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する
import paper_figure_style as fs  # noqa: E402  論文用の図の寸法と字の大きさ

RED, BLUE, ORANGE, GREEN = "#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"
# ASA-SVRG（reset）は薄い赤の破線で描く
LIGHT_RED = "#f4a3a3"
# 図の系列：(キー, 表示名, 色, 線幅, 線種)
SERIES = [("ASA_SVRG", "ASA-SVRG", RED, 2.0, "-"), ("ASA_SVRG_reset", "ASA-SVRG (reset)", LIGHT_RED, 1.8, "--"),
          ("NFG_SVRG", "NFG-SVRG", BLUE, 1.5, "-"), ("SVRG", "SVRG", ORANGE, 1.5, "-"),
          ("SGD", "SGD", GREEN, 1.5, "-")]
# 表IX・X の列の順．ASA-SVRG は reset（Algorithm 3 どおり）と continue の両方を載せる
TABLE_ORDER = ["SGD", "SVRG", "NFG_SVRG", "ASA_SVRG_reset", "ASA_SVRG"]
APPROX_METHODS = ("ASA_SVRG", "ASA_SVRG_reset", "NFG_SVRG")
APPROX_X_MIN = 4.0
# 図に描くのに必要なシード数（これより少ない系列は描かない）
REQUIRED_SEEDS = 5
# 系列のキー -> results/{データセット}/{共通の条件} の下の手法のディレクトリ名．
# SVRG・NFG-SVRG は final スナップショット，ASA-SVRG は continue（キー "ASA_SVRG"）と reset（"ASA_SVRG_reset"）
RESULT_LABELS = {"SGD": "SGD", "SVRG": "SVRG_final", "NFG_SVRG": "NFG-SVRG_final",
                 "ASA_SVRG": "ASA-SVRG_continue", "ASA_SVRG_reset": "ASA-SVRG_reset"}
DATASET_DIRS = {"CIFAR-10": "cifar10", "ImageWoof": "imagewoof"}


def method_dir(repo: str, setting: tuple, method: str) -> tuple:
    """
    概要: 1つの設定・手法のログのディレクトリと，予定のエポック数（`config.json` の `epochs`）を返す．
    引数: repo (str)．リポジトリのルート．setting (tuple)．`agg.NONCONVEX_SETTINGS` の要素．
        method (str)．"SGD"，"SVRG"，"NFG_SVRG"，"ASA_SVRG"，"ASA_SVRG_reset" のいずれか．
    戻り値: (path, planned_epochs) の組 (str, int)．path は `results/{データセット}/bs{B}_lr0.001_lambda0.0005/{手法}`．
    """
    dataset, _, _, bs, _, _, _ = setting
    path = os.path.join(repo, "results", DATASET_DIRS[dataset], f"bs{bs}_lr0.001_lambda0.0005", RESULT_LABELS[method])
    with open(os.path.join(path, "0", "config.json")) as f:
        planned_epochs = int(json.load(f)["epochs"])
    return path, planned_epochs


def curve(logs: dict, key: str, n_train: int, x_min: float, budget: float) -> tuple:
    """
    概要: 全シードで共通の評価点について，予算までの平均と標準誤差（ddof=1）の曲線を返す．打ち切られたシードがある場合は，全シードに共通する長さまでを描く．
    引数: logs (dict)．{seed: log}．key (str)．n_train (int)．x_min (float)．budget (float)．
    戻り値: (x, mean, se) の組．各要素は numpy.ndarray，形状 (評価点の数,)．
    """
    runs = list(logs.values())
    length = min(len(r[key]) for r in runs)
    x = grad_per_n(runs[0]["oracle_calls"][:length], n_train)
    values = np.array([np.asarray(r[key][:length], dtype=np.float64) for r in runs])
    mask = (x >= x_min - 1e-9) & (x <= budget + 1e-9)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
    return x[mask], values.mean(axis=0)[mask], se[mask]


def make_figure(repo: str, setting: tuple, out_dir: str, keys: list, name: str) -> str:
    """
    概要: 1つの設定の3つのグラフ（学習損失，テスト精度，近似誤差）を横に並べ，凡例を共有した図を保存する．
    引数: repo (str)．setting (tuple)．out_dir (str)．keys (list of str)．描く手法のキー（`SERIES` の順に描く）．
        name (str)．保存するファイル名（拡張子なし）．
    戻り値: name (str)．
    """
    _, _, n_train, _, _, _, budget = setting
    series = [s for s in SERIES if s[0] in keys]
    logs = {s[0]: agg.load_logs(method_dir(repo, setting, s[0])[0]) for s in series}
    # シードがそろっていない系列（ImageWoof・bs512 の reset など）は描かず，その旨を表示する
    for m in [m for m, lg in logs.items() if len(lg) < REQUIRED_SEEDS]:
        print(f"[欠損] {name}: {m} はシードが {len(logs[m])}/{REQUIRED_SEEDS} のため描かない", flush=True)
        series = [s for s in series if s[0] != m]
        del logs[m]
    keys = [s[0] for s in series]
    fig, axes = plt.subplots(1, 3, figsize=fs.figsize((12.0, 3.4)))
    panels = [("train_loss", "Training loss", 0.0, True), ("test_accuracy", "Test accuracy", 0.0, False),
              ("approx_error", r"$\|\mathbf{e}_s\|^2$", APPROX_X_MIN, True)]
    for ax, (key, ylabel, x_min, log_scale), tag in zip(axes, panels, "ABC"):
        for m, _, color, width, style in series:
            if key == "approx_error" and m not in APPROX_METHODS:
                continue
            x, mean, se = curve(logs[m], key, n_train, x_min, budget)
            lower = np.maximum(mean - se, 1e-300) if log_scale else mean - se
            # ASA-SVRG の線と帯を他の手法より前面に描く（continue（赤）を最前面，reset（薄い赤）をその次）
            z = {"#d62728": 4, "#f4a3a3": 3}.get(color, 2)
            ax.plot(x, mean, color=color, lw=fs.line_width(width), ls=style, zorder=z)
            ax.fill_between(x, lower, mean + se, color=color, alpha=0.18, lw=0, zorder=z - 1)
        if log_scale:
            ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("#grad / N")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({tag})", fontsize=fs.title_size())
        ax.grid(True, alpha=0.5)
    # reset の破線を描く図では，実線を "ASA-SVRG (continue)" と書く（図2 と同じ）
    with_reset = "ASA_SVRG_reset" in keys
    handles = [Line2D([], [], color=c, lw=fs.line_width(w), ls=st, label=f"{n} (continue)" if (with_reset and m == "ASA_SVRG") else n)
               for m, n, c, w, st in series]
    fs.legend(fig, handles, dict(ncol=len(handles), fontsize=9, handlelength=2.5), 0.91)
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=200)
    plt.close(fig)
    return name


def mean_se(values) -> tuple:
    """
    概要: 平均と標準誤差（ddof=1）を返す．
    引数: values (list of float)．
    戻り値: (mean, se) の組 (float, float)．
    """
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(arr.size))


def aggregate(repo: str) -> list:
    """
    概要: 全設定・全手法について，予算でのテスト精度，予算の後半の精度の変化の平均，予算での学習損失を集計する
        （定義は `agg.accuracy_within_budget`，`agg.mean_abs_accuracy_change` と同じ）．
    引数: repo (str)．
    戻り値: rows (list of dict)．
    """
    rows = []
    for setting in agg.NONCONVEX_SETTINGS:
        dataset, _, n_train, bs, _, _, budget = setting
        for m in TABLE_ORDER:
            d, planned = method_dir(repo, setting, m)
            logs = agg.load_logs(d)
            finals = [agg.accuracy_within_budget(l, n_train, budget, planned) for l in logs.values()]
            changes = [c for c in (agg.mean_abs_accuracy_change(l, n_train, budget) for l in logs.values())
                       if np.isfinite(c)]
            rows.append({"dataset": dataset, "bs": bs, "budget": budget, "method": m, "dir": d,
                         "acc": mean_se([100 * f[0] for f in finals]),
                         "seed_acc": [100 * f[0] for f in finals],
                         "terminated": sum(f[2] for f in finals), "n": len(finals),
                         "change": mean_se([100 * c for c in changes]) if changes else None})
    return rows


def find(rows: list, dataset: str, bs: int, m: str) -> dict:
    """
    概要: 集計行を探す．
    引数: rows (list of dict)．dataset (str)．bs (int)．m (str)．
    戻り値: row (dict)．
    """
    return next(r for r in rows if r["dataset"] == dataset and r["bs"] == bs and r["method"] == m)


