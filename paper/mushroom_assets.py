"""
Mushroom（4.1節）の試行の読み込みと，図1 に使う共通の関数（平均と標準誤差，$ \\hat{r} $，誤差床）をまとめたモジュール．

`load_runs` は `results/mushroom/{条件}/{手法}/{シード}` の試行のうち，reset（`inner_start` が `snapshot`）と SGD の試行を読み込む
（図1 は Algorithm どおりの reset を描く）．横軸 $ \\#\\mathrm{grad}/N $ は `grad_count.grad_per_n` で求める．

使い方（リポジトリのルートで）:
    python paper/mushroom_assets.py results/mushroom <図の保存先> <表の保存先>
"""

import json
import os


import numpy as np  # noqa: E402
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する

METHODS = ["SGD", "SVRG", "NFG_SVRG", "ASA_SVRG"]
METHOD_LABELS = {"SGD": "SGD", "SVRG": "SVRG", "NFG_SVRG": "NFG-SVRG", "ASA_SVRG": "ASA-SVRG"}
BUDGET = 31.0
APPROX_X_MIN = 4.0
HAT_R_THRESHOLD = 1e-12
TAIL_WINDOW = 20
POSITIVE_FLOOR = 1e-300
# 目的関数誤差の図の縦軸の下限（丸め誤差の水準より下の帯を描かない）
GAP_Y_MIN = 1e-17


def load_runs(experiment_dir: str) -> list:
    """
    概要: `results/mushroom` の全試行（`log.json` と `config.json` の組）を読み込む．
    引数: experiment_dir (str)．`results/mushroom`（`{条件}/{手法}/{シード}` の配置）．手法は `config.json` の `method` で判定する．
    戻り値: runs (list of dict)．各要素は `method` (str)，`sampling` (str)，`target_rho` (float)，
        `seed` (int)，`config` (dict)，`log` (dict)，`x` (numpy.ndarray, 形状 (T,)．$ \\#\\mathrm{grad}/N $) を持つ．
    """
    runs = []
    for run_dir, _, files in sorted(os.walk(experiment_dir)):
        if "config.json" not in files:
            continue
        with open(os.path.join(run_dir, "config.json")) as f:
            config = json.load(f)
        if config["method"] not in METHODS:
            continue
        run = load_run(run_dir, config["method"], str(config["seed"]))
        if run is not None:
            runs.append(run)
    return runs


def load_run(run_dir: str, method: str, seed: str):
    """
    概要: 1つの試行のログと設定を読み込む．
    引数: run_dir (str)．method (str)．seed (str)．
    戻り値: run (dict または None)．ファイルが揃っていない場合と，continue（`inner_start` が `last_iterate`）の試行は None．
    """
    log_path, config_path = os.path.join(run_dir, "log.json"), os.path.join(run_dir, "config.json")
    if not (os.path.exists(log_path) and os.path.exists(config_path)):
        return None
    with open(config_path) as f:
        config = json.load(f)
    # 図1 は Algorithm どおり（reset）の試行だけを使うので，continue の試行は読まない．
    if config.get("inner_start", "snapshot") == "last_iterate":
        return None
    with open(log_path) as f:
        log = json.load(f)
    x = grad_per_n(log["oracle_calls"], config["N_train"])
    return {"method": method, "sampling": config["sampling"], "target_rho": float(config["target_rho"]),
            "seed": int(seed), "config": config, "log": log, "x": x}


def select_runs(runs: list, method: str, sampling: str, target_rho: float) -> list:
    """
    概要: 手法・サンプリング方式・$ \\rho $ で試行を絞り込み，シード順に並べる．
    引数: runs (list of dict)．method (str)．sampling (str)．target_rho (float)．
    戻り値: selected (list of dict)．
    """
    selected = [r for r in runs if r["method"] == method and r["sampling"] == sampling
                and abs(r["target_rho"] - target_rho) < 1e-9]
    return sorted(selected, key=lambda r: r["seed"])


def mean_and_se(runs: list, key: str, x_min: float, x_max: float):
    """
    概要: 全シードで共通の評価点について，指標の算術平均と標準誤差を計算する．
    引数: runs (list of dict)．同一条件の試行．key (str)．指標名．x_min (float)，x_max (float)．横軸の範囲．
    戻り値: x (numpy.ndarray, 形状 (T,))，mean (numpy.ndarray, 形状 (T,))，se (numpy.ndarray, 形状 (T,))．
    """
    length = min(len(r["log"][key]) for r in runs)
    x = runs[0]["x"][:length]
    values = np.array([np.asarray(r["log"][key][:length], dtype=np.float64) for r in runs])
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(runs))
    mask = (x >= x_min - 1e-9) & (x <= x_max + 1e-9)
    return x[mask], mean[mask], se[mask]
