r"""
Mushroom（4.1節）の10構成の定義（`CONFIGS`）と，表V〜VII と本文の数値の計算に使う関数をまとめたモジュール．

計算の定義は，論文の数値を求めた集計（E13 の集計 `analysis_e13.py`）と同じである．

- 試行の読み込み（`load_runs`）：`results/mushroom` の全ての試行（SGD を含む）を読み，横軸を論文の数え方の
  $ \#\mathrm{grad}/N $（`grad_count.grad_per_n`．SVRG 系は $ 3s $）にする．構成は `config.json` の `method` と
  `inner_start` で区別する．
- $ s_{\mathrm{end}} $（`s_end_of`）：$ \Delta_{s} = f({\mathbf z}_{s}) - f({\mathbf w}^{*}) > 10^{-12} $ が $ s = 1 $ から続く
  最後の外側ループ．
- 試行ごとの縮小率 $ r_{c} = \exp(a_{c}) $（`hat_r_seed`）：$ s = 1, \dots, s_{\mathrm{end}} $ で $ \log \Delta_{s} $ を $ s $ に
  最小二乗で直線あてはめした傾き $ a_{c} $ から求める．$ s_{\mathrm{end}} = 2 $ では $ \Delta_{2}/\Delta_{1} $ と同じ値になる
  （表V の ¶）．$ \hat{r} $ は5シードの $ r_{c} $ の平均である．
- 到達の $ \#\mathrm{grad}/N $（`reach_grad_n`）：目的関数誤差が初めて $ 10^{-12} $ 以下になる評価点．
- 観測された誤差床（`tail_stat`）：最後の20外側ループ（有限の値）の算術平均（表VII）または中央値．
- 平均 ± 標準誤差（`mean_se`，`fmt_mse`．`ddof=1`）と，表のセル（`hat_r_cell`，`reach_cell`）．
"""

import json
import os
import sys

import numpy as np

_PROGRAMS_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
OUTPUTS_DIR = os.path.join(REVIEW_ROOT, "results")
EXPERIMENT_DIR = os.path.join(OUTPUTS_DIR, "mushroom")
sys.path.insert(0, _PROGRAMS_DIR)
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する

# 10構成：(表示名, 手法名, inner_start, E11 で追加した構成か)
CONFIGS = [
    ("SVRG / random / reset", "SVRG_random", "snapshot", False),
    ("SVRG / random / continue", "SVRG_random", "last_iterate", True),
    ("SVRG / final / reset = continue", "SVRG", "snapshot", False),
    ("SVRG / average / reset", "SVRG_average", "snapshot", True),
    ("SVRG / average / continue", "SVRG_average", "last_iterate", True),
    ("NFG-SVRG / random / reset", "NFG_SVRG_random", "snapshot", False),
    ("NFG-SVRG / random / continue", "NFG_SVRG_random", "last_iterate", True),
    ("NFG-SVRG / final / reset = continue", "NFG_SVRG", "snapshot", False),
    ("ASA-SVRG / average / reset", "ASA_SVRG", "snapshot", False),
    ("ASA-SVRG / average / continue", "ASA_SVRG", "last_iterate", True),
]
# 表VII の行：SGD と，平均勾配を使う5構成（NFG-SVRG・ASA-SVRG）．(手法名, inner_start)．SGD の inner_start は None
SGD_CONFIG = ("SGD", None)
FLOOR_CONFIGS = [SGD_CONFIG] + [(m, s) for _, m, s, _ in CONFIGS if m.startswith(("NFG", "ASA"))]
RHO_CONDITIONS = [0.5, 0.64, 0.8, 1.0, 2.0, 10.0, 298.4]
UNIFORM_RHOS = [0.5, 1.0, 298.4]
SAMPLINGS = ("random_reshuffle", "uniform_with_replacement")
SEEDS = [0, 1, 2, 3, 4]
HAT_R_THRESHOLD = 1e-12
TAIL_WINDOW = 20


# ---------------------------------------------------------------- 読み込み

def load_runs(experiment_dir: str = EXPERIMENT_DIR) -> list:
    r"""
    概要: `results/mushroom` の全ての試行（10構成と SGD）を読み込む．
    引数: experiment_dir (str)．`results/mushroom`（`{条件}/{手法}/{シード}` の配置）．
    戻り値: runs (list of dict)．各要素は `method`，`inner_start`，`sampling`，`target_rho`，`seed`，`config`，`log`，
        `x`（$ \#\mathrm{grad}/N $，numpy.ndarray，形状 (T,)），`run_dir` を持つ．
    """
    runs = []
    for run_dir, _, files in sorted(os.walk(experiment_dir)):
        if "config.json" in files and "log.json" in files:
            runs.append(_load_run(run_dir))
    return runs


def _load_run(run_dir: str) -> dict:
    r"""
    概要: 1試行の `log.json` と `config.json` を読み込む．
    引数: run_dir (str)．
    戻り値: run (dict)．`load_runs` を参照．
    """
    with open(os.path.join(run_dir, "log.json")) as f:
        log = json.load(f)
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    return {
        "method": config["method"], "inner_start": config.get("inner_start"), "sampling": config["sampling"],
        "target_rho": float(config["target_rho"]), "seed": int(config["seed"]), "config": config, "log": log,
        "x": grad_per_n(log["oracle_calls"], float(config["N_train"])), "run_dir": run_dir,
    }


def select(runs: list, method: str, inner_start, sampling: str, rho: float) -> list:
    r"""
    概要: 構成・サンプリング方式・$ \rho $ で試行を選び，シードの順に並べる．
    引数: runs (list of dict)．method (str)．inner_start (str または None．SGD は None)．sampling (str)．rho (float)．
    戻り値: selected (list of dict)．
    """
    out = [r for r in runs if r["method"] == method and r["sampling"] == sampling
           and abs(r["target_rho"] - rho) < 1e-9 and (inner_start is None or r["inner_start"] == inner_start)]
    return sorted(out, key=lambda r: r["seed"])


# ---------------------------------------------------------------- 統計量

def mean_se(values) -> tuple:
    r"""
    概要: None と非有限の値を除いた平均と標準誤差（`ddof=1`）を返す．
    引数: values (iterable of float または None)．
    戻り値: (mean, se, n) の組．値が無い場合は (nan, nan, 0)，1つの場合は標準誤差を0とする．
    """
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    se = float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
    return float(v.mean()), se, int(v.size)


def fmt_mse(values, scale: float = 1.0, digits: int = 2) -> str:
    r"""
    概要: 「平均 ± 標準誤差」の文字列（`scale` で割った値）を返す．値の数が5未満なら数を添える．
    引数: values (iterable)．scale (float)．digits (int)．
    戻り値: text (str)．値が無ければ "—"．
    """
    m, se, n = mean_se(values)
    if n == 0:
        return "—"
    text = f"{m / scale:.{digits}f} ± {se / scale:.{digits}f}"
    return text + (f" (n={n})" if n < len(SEEDS) else "")


def s_end_of(run: dict) -> int:
    r"""
    概要: $ \Delta_{s} > 10^{-12} $ が $ s = 1 $ から続く最後の外側ループ $ s_{\mathrm{end}} $ を返す．
    引数: run (dict)．
    戻り値: s_end (int)．
    """
    delta = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    s_end = 0
    for s in range(1, len(delta)):
        if not (np.isfinite(delta[s]) and delta[s] > HAT_R_THRESHOLD):
            break
        s_end = s
    return s_end


def hat_r_seed(run: dict):
    r"""
    概要: 1シードの $ r_{c} = \exp(a_{c}) $ を返す（$ s = 1, \dots, s_{\mathrm{end}} $ の最小二乗．$ s_{\mathrm{end}} = 2 $ では
        $ \Delta_{2}/\Delta_{1} $ と同じ値）．
    引数: run (dict)．
    戻り値: r_c (float) または None（$ s_{\mathrm{end}} < 2 $）．
    """
    s_end = s_end_of(run)
    if s_end < 2:
        return None
    delta = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    s = np.arange(1, s_end + 1)
    return float(np.exp(np.polyfit(s, np.log(delta[1:s_end + 1]), 1)[0]))


def reach_grad_n(run: dict, threshold: float = HAT_R_THRESHOLD):
    r"""
    概要: 目的関数誤差が初めて `threshold` 以下になる評価点の $ \#\mathrm{grad}/N $ を返す．
    引数: run (dict)．threshold (float)．
    戻り値: value (float) または None（到達しない場合）．
    """
    gap = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    hit = np.nonzero(np.isfinite(gap) & (gap <= threshold))[0]
    return float(run["x"][hit[0]]) if hit.size else None


def tail_stat(run: dict, key: str, stat: str = "mean") -> float:
    r"""
    概要: 最後の20外側ループ（有限の値）の算術平均（`stat="mean"`．表VII の観測された誤差床）または中央値
        （`stat="median"`）を返す．
    引数: run (dict)．key (str)．stat (str)．
    戻り値: value (float)．有限の値が無い場合は NaN．
    """
    v = np.asarray(run["log"][key], dtype=np.float64)
    v = v[np.isfinite(v)][-TAIL_WINDOW:]
    if v.size == 0:
        return float("nan")
    return float(np.median(v)) if stat == "median" else float(np.mean(v))


# ---------------------------------------------------------------- 表のセル

def hat_r_cell(selected: list, scale: float = 1e-2) -> str:
    r"""
    概要: 表V の1つのセル（$ r_{c} $ の平均 ± 標準誤差，$ \times 10^{-2} $）．$ s_{\mathrm{end}} = 2 $ のシードがあれば ¶ を付ける．
    引数: selected (list of dict)．scale (float)．
    戻り値: text (str)．
    """
    if not selected:
        return "—"
    text = fmt_mse([hat_r_seed(r) for r in selected], scale)
    n_none = sum(hat_r_seed(r) is None for r in selected)
    return text + ("¶" if any(s_end_of(r) == 2 for r in selected) else "") + (f" (s_end<2: {n_none})" if n_none else "")


def reach_cell(selected: list) -> str:
    r"""
    概要: 表VI の1つのセル（$ 10^{-12} $ への到達の $ \#\mathrm{grad}/N $ の平均 ± 標準誤差と，到達しなかった試行の数）．
    引数: selected (list of dict)．
    戻り値: text (str)．
    """
    if not selected:
        return "—"
    values = [reach_grad_n(r) for r in selected]
    n_miss = sum(v is None for v in values)
    return fmt_mse(values, 1.0, 1) + (f" (not reached: {n_miss})" if n_miss else "")
