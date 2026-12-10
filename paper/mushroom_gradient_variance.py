"""
Mushroom（L2正則化付きロジスティック回帰）の最適解 w* における確率的勾配の分散 σ² を計算し，
独立一様サンプリングで観測された誤差の床と σ²/K を比べるスクリプト（4.1節の本文の値）．

- シードごとに，実験と同じ学習データ（`experiments/mushroom/rho_sampling` の `data.load_dataloader`）と，そのシードの試行の
  `config.json` の正則化係数 λ（シードの学習データから求めた値）で w* を L-BFGS-B により求め，σ² と σ²/K（K = N）を計算する．
- 観測された床は，試行ごとの最後の20外側ループの算術平均（論文の表VII と同じ定義）である．平均勾配を使う5構成
  （NFG-SVRG の random・reset，random・continue，final と ASA-SVRG の reset，continue）と ρ = 0.5，1，298.4 について，
  シードごとに 近似誤差の床 ÷ (σ²/K) を求めて5シードで平均する（論文の「1.07〜1.18倍」）．
- 目的関数誤差の床について，SGD と NFG-SVRG・ASA-SVRG の比（論文の「約5〜50倍」．ρ ごとの比と，論文の数値を求めた集計と同じ
  全体の最小・最大による比）と，構成の間の差（論文の「最大で約20%」）も求める．

学習は行わない．

使い方（リポジトリのルートで）:
    python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom <出力md>
"""

import itertools
import json
import os
import sys

import numpy as np
import scipy.optimize as scipy_opt


def load_e1_data(program_dir: str, seed: int):
    """
    概要: 実験と同じ前処理（9:1 の層化分割，学習データの統計量による標準化）で学習データを読み込む．
    引数:
        program_dir (str)．
        seed (int)．データ分割の乱数シード．
    戻り値:
        X (numpy.ndarray)，形状 (N, d+1)．末尾に切片用の1の列を加えた特徴量．
        y (numpy.ndarray)，形状 (N,)．教師信号（0 または 1）．
    """
    sys.path.insert(0, program_dir)
    from data import load_dataloader  # noqa: E402

    train_loader, _ = load_dataloader(seed=seed, batch_size=1)
    X_t, y_t = train_loader.dataset.tensors[:2]
    X = X_t.double().numpy()
    y = y_t.double().numpy().reshape(-1)
    return np.hstack([X, np.ones((X.shape[0], 1))]), y


def objective_and_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float):
    """
    概要: L2正則化付き二値交差エントロピー損失 f と勾配を計算する．
    引数:
        theta (numpy.ndarray)，形状 (d+1,)．パラメータ．
        X (numpy.ndarray)，形状 (N, d+1)．特徴量．
        y (numpy.ndarray)，形状 (N,)．教師信号．
        lam (float)．L2正則化係数．
    戻り値: (f, grad) の組．f は float，grad は形状 (d+1,) の numpy.ndarray．
    """
    z = X @ theta
    f = np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * theta @ theta
    p = 1.0 / (1.0 + np.exp(-z))
    grad = X.T @ (p - y) / X.shape[0] + lam * theta
    return f, grad


def per_sample_grad_variance(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """
    概要: σ² = (1/N) Σ_n ||∇f_n(θ) − ∇f(θ)||² を計算する．正則化項は f_n と f で共通のため打ち消し合う．
    引数:
        theta (numpy.ndarray)，形状 (d+1,)．評価点．
        X (numpy.ndarray)，形状 (N, d+1)．特徴量．
        y (numpy.ndarray)，形状 (N,)．教師信号．
    戻り値: sigma2 (float)．確率的勾配の分散．
    """
    p = 1.0 / (1.0 + np.exp(-(X @ theta)))
    G = X * (p - y)[:, None]
    return float(np.mean(np.sum((G - G.mean(axis=0)) ** 2, axis=1)))


# 平均勾配を使う構成：(表示名, results/mushroom の手法のディレクトリ名)
AVERAGE_GRADIENT_CONFIGS = [("NFG-SVRG（random，reset）", "NFG-SVRG_random_reset"),
                            ("NFG-SVRG（random，continue）", "NFG-SVRG_random_continue"),
                            ("NFG-SVRG（final）", "NFG-SVRG_final"),
                            ("ASA-SVRG（reset）", "ASA-SVRG_reset"),
                            ("ASA-SVRG（continue）", "ASA-SVRG_continue")]
UNIFORM_RHOS = [0.5, 1.0, 298.4]
SEEDS = [0, 1, 2, 3, 4]
TAIL_WINDOW = 20


def load_log(e1_dir: str, rho: float, label: str, seed: int) -> dict:
    """
    概要: 独立一様サンプリングの1試行の `log.json` と `config.json` を読み込む．
    引数: e1_dir (str)．`results/mushroom`．rho (float)．label (str)．手法のディレクトリ名．seed (int)．
    戻り値: (log, config) の組（どちらも dict）．
    """
    run_dir = os.path.join(e1_dir, f"uniform_with_replacement_rho{rho}", label, str(seed))
    with open(os.path.join(run_dir, "log.json")) as f:
        log = json.load(f)
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    return log, config


def tail_mean(values) -> float:
    """
    概要: 有限の値の最後の20点の算術平均（観測された床）を返す．
    引数: values (list of float)．
    戻り値: floor (float)．
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr[-TAIL_WINDOW:]))


def seed_variance(program_dir: str, e1_dir: str, seed: int) -> dict:
    """
    概要: 1シードの w*，σ²，σ²/K を求める．λ はそのシードの試行の `config.json` の値を使う．
    引数: program_dir (str)．e1_dir (str)．seed (int)．
    戻り値: row (dict)．`seed`，`N`，`lam`，`f_star`，`f_star_config`，`grad_sq`，`sigma2`，`sigma2_over_k`．
    """
    _, config = load_log(e1_dir, 1.0, "NFG-SVRG_final", seed)
    lam = config["reg_lambda"]
    X, y = load_e1_data(program_dir, seed)
    res = scipy_opt.minimize(objective_and_grad, np.zeros(X.shape[1]), args=(X, y, lam), jac=True,
                             method="L-BFGS-B", options={"maxiter": 10000, "gtol": 1e-14, "ftol": 1e-16})
    f_star, g = objective_and_grad(res.x, X, y, lam)
    sigma2 = per_sample_grad_variance(res.x, X, y)
    return {"seed": seed, "N": X.shape[0], "lam": lam, "f_star": f_star, "f_star_config": config["f_star"],
            "grad_sq": float(g @ g), "sigma2": sigma2, "sigma2_over_k": sigma2 / X.shape[0]}


def floor_rows(e1_dir: str, variances: dict) -> list:
    """
    概要: 平均勾配を使う5構成と3つの ρ について，目的関数誤差と近似誤差の床，床 ÷ (σ²/K) を求める．
    引数: e1_dir (str)．variances (dict)．{シード: `seed_variance` の戻り値}．
    戻り値: rows (list of dict)．`config`，`rho`，`obj`，`approx`（5シードの平均），`ratio`（シードごとの比の平均）．
    """
    rows = []
    for (name, label), rho in itertools.product(AVERAGE_GRADIENT_CONFIGS, UNIFORM_RHOS):
        obj, approx, ratio = [], [], []
        for seed in SEEDS:
            log, _ = load_log(e1_dir, rho, label, seed)
            obj.append(tail_mean(log["objective_gap"]))
            approx.append(tail_mean(log["approx_error"]))
            ratio.append(approx[-1] / variances[seed]["sigma2_over_k"])
        rows.append({"config": name, "rho": rho, "obj": float(np.mean(obj)), "approx": float(np.mean(approx)),
                     "ratio": float(np.mean(ratio))})
    return rows


def sgd_floors(e1_dir: str) -> dict:
    """
    概要: SGD の目的関数誤差の床（5シードの平均）を ρ ごとに求める．
    引数: e1_dir (str)．
    戻り値: floors (dict)．{ρ: 床}．
    """
    return {rho: float(np.mean([tail_mean(load_log(e1_dir, rho, "SGD", s)[0]["objective_gap"]) for s in SEEDS]))
            for rho in UNIFORM_RHOS}


def format_report(variances: dict, rows: list, sgd: dict) -> list:
    """
    概要: 集計の Markdown の行を作る．
    引数: variances (dict)．rows (list of dict)．sgd (dict)．
    戻り値: lines (list of str)．
    """
    lines = ["# Mushroom：w* での確率的勾配の分散 σ² と，独立一様サンプリングで観測された床", "",
             "## 表1：シードごとの σ²/K", "",
             "| シード | N（=K） | λ | f* | f* と config.json の f_star の相対差 | ‖∇f(w*)‖² | σ² | 項(i)の値 2σ² | σ²/K |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in variances.values():
        rel = abs(v["f_star"] - v["f_star_config"]) / v["f_star_config"]
        lines.append(f"| {v['seed']} | {v['N']} | {v['lam']:.4f} | {v['f_star']:.10f} | {rel:.1e} | {v['grad_sq']:.1e} | "
                     f"{v['sigma2']:.4f} | {2 * v['sigma2']:.4f} | {v['sigma2_over_k']:.4e} |")
    s2k = np.array([v["sigma2_over_k"] for v in variances.values()])
    lines += ["", f"σ²/K の5シードの平均：{s2k.mean():.4e}（範囲 {s2k.min():.4e}〜{s2k.max():.4e}）", "",
              "## 表2：観測された床（最後の20外側ループの算術平均，5シードの平均）と σ²/K の比", "",
              "| 構成 | ρ | 目的関数誤差の床 | 近似誤差の床 | 近似誤差の床 ÷ (σ²/K)（シードごとの比の平均） |",
              "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['config']} | {r['rho']:g} | {r['obj']:.4e} | {r['approx']:.4e} | {r['ratio']:.3f} |")
    ratios = [r["ratio"] for r in rows]
    objs = [r["obj"] for r in rows]
    lines += ["", f"近似誤差の床 ÷ (σ²/K) の範囲（5構成 × 3 ρ）：{min(ratios):.3f}〜{max(ratios):.3f}",
              f"目的関数誤差の床の範囲：{min(objs):.3e}〜{max(objs):.3e}"]
    for rho in UNIFORM_RHOS:
        sub = [r["obj"] for r in rows if r["rho"] == rho]
        lines.append(f"- ρ = {rho:g}：構成の間の目的関数誤差の床の差 (最大 − 最小) ÷ 最大 = {1 - min(sub) / max(sub):.1%}")
    lines += ["",
              "## 表3：SGD の目的関数誤差の床と，NFG-SVRG・ASA-SVRG の床との比", "",
              "| ρ | SGD の床 | SGD ÷ （5構成の床の最大） | SGD ÷ （5構成の床の最小） |", "|---:|---:|---:|---:|"]
    for rho, value in sgd.items():
        sub = [r["obj"] for r in rows if r["rho"] == rho]
        lines.append(f"| {rho:g} | {value:.3e} | {value / max(sub):.1f} | {value / min(sub):.1f} |")
    lines += ["", "論文の数値を求めた集計（E13 の集計）と同じく，SGD の床の最小と最大を，5構成 × 3 ρ の床の最大と最小で割ると "
              f"{min(sgd.values()) / max(objs):.1f}〜{max(sgd.values()) / min(objs):.1f} 倍である（論文の「約5〜50倍」）．"]
    return lines


def main():
    """
    概要: 5シードについて σ²/K を求め，観測された床と比べた結果を Markdown で保存する．
    引数: なし（コマンドライン引数を用いる）
    戻り値: なし
    """
    program_dir, e1_dir, out_path = sys.argv[1:4]
    variances = {seed: seed_variance(program_dir, e1_dir, seed) for seed in SEEDS}
    lines = format_report(variances, floor_rows(e1_dir, variances), sgd_floors(e1_dir))
    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
