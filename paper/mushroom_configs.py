r"""
Mushroom（4.1節）の10構成の定義（`CONFIGS`）と，表V〜VII の値の計算に使う関数をまとめたモジュール．

- 試行の読み込み（`load_runs`．`results/mushroom` の試行を，`config.json` の `method` と `inner_start` で構成に分ける）．
- 経験的な縮小率 $ \hat{r} $（`hat_r_lsq`）：シードごとに，$ \Delta_{s} = f({\mathbf z}_{s}) - f({\mathbf w}^{*}) $ が
  外側ループ1から続けて $ 10^{-12} $ より大きい範囲で $ \log \Delta_{s} $ を $ s $ に最小二乗で直線あてはめし，
  傾き $ a_{c} $ から $ \exp(a_{c}) $ を求める（3点未満のシードは除く）．
- 到達の $ \#\mathrm{grad}/N $（`reach_grad_n`），最後の20外側ループの算術平均（`tail_mean`．表VII の誤差床）と中央値（`tail_median`），
  平均 ± 標準誤差（`mean_se`）．
"""

import json
import os

import numpy as np

_PROGRAMS_DIR = os.path.dirname(os.path.abspath(__file__))
REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
OUTPUTS_DIR = os.path.join(REVIEW_ROOT, "results")
EXPERIMENT_DIR = os.path.join(OUTPUTS_DIR, "mushroom")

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
RHO_CONDITIONS = [0.5, 0.64, 0.8, 1.0, 2.0, 10.0, 298.4]
UNIFORM_RHOS = [0.5, 1.0, 298.4]
SAMPLINGS = ("random_reshuffle", "uniform_with_replacement")
SEEDS = [0, 1, 2, 3, 4]
HAT_R_THRESHOLD = 1e-12
# 到達の閾値は $ \\hat{r} $ の回帰範囲の閾値にそろえる．
REACH_THRESHOLD = HAT_R_THRESHOLD
TAIL_WINDOW = 20


def load_runs(experiment_dir: str = EXPERIMENT_DIR) -> list:
    """
    概要: `CONFIGS` に含まれる手法の全ての試行を読み込む．構成は `config.json` の `inner_start` で区別する．
    引数: experiment_dir (str)．`results/mushroom`（`{条件}/{手法}/{シード}` の配置）．手法と構成は `config.json` で判定する．
    戻り値: runs (list of dict)．各要素は `method`，`inner_start`，`sampling`，`target_rho`，`seed`，`config`，`log`，
        `x`（$ \\#\\mathrm{grad}/N $，numpy.ndarray 形状 (T,)），`run_dir` を持つ．
    """
    methods = {method for _, method, _, _ in CONFIGS}
    runs = []
    for run_dir, _, files in sorted(os.walk(experiment_dir)):
        if "config.json" not in files:
            continue
        run = _load_run(run_dir)
        if run is not None and run["method"] in methods:
            runs.append(run)
    return runs


def _load_run(run_dir: str):
    """
    概要: 1試行の `log.json` と `config.json` を読み込む．
    引数: run_dir (str)．
    戻り値: run (dict) または None（ファイルが無い場合）．
    """
    log_path, config_path = os.path.join(run_dir, "log.json"), os.path.join(run_dir, "config.json")
    if not (os.path.exists(log_path) and os.path.exists(config_path)):
        return None
    with open(log_path) as f:
        log = json.load(f)
    with open(config_path) as f:
        config = json.load(f)
    return {
        "method": config["method"], "inner_start": config["inner_start"], "sampling": config["sampling"],
        "target_rho": float(config["target_rho"]), "seed": int(config["seed"]), "config": config, "log": log,
        "x": np.asarray(log["oracle_calls"], dtype=np.float64) / float(config["N_train"]), "run_dir": run_dir,
    }


def select_runs(runs: list, method: str, inner_start: str, sampling: str, target_rho: float) -> list:
    """
    概要: 手法・内側ループの開始点・サンプリング・$ \\rho $ で試行を絞り込み，シード順に並べる．
    引数: runs (list of dict)．method (str)．inner_start (str)．sampling (str)．target_rho (float)．
    戻り値: selected (list of dict)．
    """
    selected = [r for r in runs if r["method"] == method and r["inner_start"] == inner_start
                and r["sampling"] == sampling and abs(r["target_rho"] - target_rho) < 1e-9]
    return sorted(selected, key=lambda r: r["seed"])


def hat_r_lsq(run: dict):
    """
    概要: 1シードの実測の縮小率 $ \\exp(a_{c}) $ を最小二乗で求める（`make_report090_e1.compute_hat_r_lsq` と同じ）．
    引数: run (dict)．`log` に `objective_gap` を持つ．
    戻り値: hat_r (float) または None（$ s_{\\mathrm{end}} < 3 $ の場合）．
    """
    delta = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    s_end = 0
    for s in range(1, len(delta)):
        if not (np.isfinite(delta[s]) and delta[s] > HAT_R_THRESHOLD):
            break
        s_end = s
    if s_end < 3:
        return None
    s = np.arange(1, s_end + 1)
    slope = np.polyfit(s, np.log(delta[1:s_end + 1]), 1)[0]
    return float(np.exp(slope))


def reach_grad_n(run: dict, threshold: float = REACH_THRESHOLD):
    """
    概要: 目的関数誤差が初めて `threshold` 以下になる評価点の $ \\#\\mathrm{grad}/N $ を返す．
    引数: run (dict)．threshold (float)．
    戻り値: value (float) または None（到達しない場合）．
    """
    gap = np.asarray(run["log"]["objective_gap"], dtype=np.float64)
    hit = np.nonzero(np.isfinite(gap) & (gap <= threshold))[0]
    return float(run["x"][hit[0]]) if hit.size else None


def tail_median(run: dict, key: str, window: int = TAIL_WINDOW) -> float:
    """
    概要: 最後の `window` 外側ループ（有限の値）の中央値を返す（`make_e1_paper_assets.tail_median` と同じ）．
    引数: run (dict)．key (str)．window (int)．
    戻り値: value (float)．有限の値が無い場合は NaN．
    """
    values = np.asarray(run["log"][key], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values[-window:])) if values.size else float("nan")


def tail_mean(run: dict, key: str, window: int = TAIL_WINDOW) -> float:
    """
    概要: 最後の `window` 外側ループ（有限の値）の算術平均を返す．論文の表VII の誤差床（observed error floor）の定義である．
    引数: run (dict)．key (str)．window (int)．
    戻り値: value (float)．有限の値が無い場合は NaN．
    """
    values = np.asarray(run["log"][key], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values[-window:])) if values.size else float("nan")


def mean_se(values) -> tuple:
    """
    概要: None と非有限の値を除いた平均と標準誤差（`ddof=1`）を返す．
    引数: values (iterable)．
    戻り値: (mean, se, n) の組．値が無ければ (NaN, NaN, 0)，1つなら標準誤差は NaN．
    """
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), 0
    se = float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else float("nan")
    return float(arr.mean()), se, int(arr.size)
