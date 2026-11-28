"""
Mushroom（L2正則化付きロジスティック回帰）の最適解 w* における確率的勾配の分散 σ² を計算し，
独立一様サンプリングで観測された近似誤差の床と σ²/K を比べるスクリプト（4.1節の本文の値）．

`experiments/mushroom/rho_sampling` のデータ読み込み関数（`data.load_dataloader`）で実験と同じ学習データを作る．学習は行わない．

使い方（リポジトリのルートで）:
    python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom <出力md>
"""

import glob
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


# 手法名 -> results/mushroom の手法のディレクトリ名（NFG_SVRG は final スナップショット，ASA_SVRG は reset）
RESULT_LABELS = {"NFG_SVRG": "NFG-SVRG_final", "ASA_SVRG": "ASA-SVRG_reset"}


def observed_floor(e1_dir: str, method: str, seed: int) -> float:
    """
    概要: 独立一様サンプリング・ρ=1 の近似誤差の床（最後の20外側ループの中央値）を求める．
    引数:
        e1_dir (str)．`results/mushroom`．
        method (str)．"NFG_SVRG" または "ASA_SVRG"．
        seed (int)．シード．
    戻り値: floor (float)．
    """
    pattern = os.path.join(e1_dir, "uniform_with_replacement_rho1.0_*", RESULT_LABELS[method], str(seed), "log.json")
    log = json.load(open(glob.glob(pattern)[0]))
    return float(np.median(np.asarray(log["approx_error"], dtype=float)[-20:]))


def main():
    """
    概要: 5シードについて w*，σ²，σ²/K と観測された床を計算し，Markdown の表として保存する．
    引数: なし（コマンドライン引数を用いる）
    戻り値: なし
    """
    program_dir, e1_dir, out_path = sys.argv[1:4]
    config = json.load(open(glob.glob(os.path.join(
        e1_dir, "uniform_with_replacement_rho1.0_*", "SVRG_final", "0", "config.json"))[0]))
    lam = config["reg_lambda"]
    rows = []
    for seed in range(5):
        X, y = load_e1_data(program_dir, seed)
        N = X.shape[0]
        res = scipy_opt.minimize(objective_and_grad, np.zeros(X.shape[1]), args=(X, y, lam), jac=True,
                                 method="L-BFGS-B", options={"maxiter": 10000, "gtol": 1e-14, "ftol": 1e-16})
        f_star, g = objective_and_grad(res.x, X, y, lam)
        sigma2 = per_sample_grad_variance(res.x, X, y)
        rows.append((seed, N, f_star, float(g @ g), sigma2, 2 * sigma2, sigma2 / N,
                     observed_floor(e1_dir, "NFG_SVRG", seed), observed_floor(e1_dir, "ASA_SVRG", seed)))
    lines = ["| シード | N（=K） | f* | ‖∇f(w*)‖² | σ² | 項(i)の値 2σ² | σ²/K | 観測された床 NFG | 観測された床 ASA |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| {} | {} | {:.10f} | {:.1e} | {:.4f} | {:.4f} | {:.3e} | {:.3e} | {:.3e} |".format(*r))
    arr = np.array([r[4:] for r in rows])
    lines.append("")
    lines.append(f"平均：σ² = {arr[:, 0].mean():.4f}，σ²/K = {arr[:, 2].mean():.3e}，"
                 f"床 NFG = {arr[:, 3].mean():.3e}，床 ASA = {arr[:, 4].mean():.3e}，"
                 f"床 ASA ÷ (σ²/K) = {(arr[:, 4] / arr[:, 2]).mean():.3f}，床 NFG ÷ (σ²/K) = {(arr[:, 3] / arr[:, 2]).mean():.3f}")
    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
