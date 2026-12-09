"""
実験結果の保存先の規則を定めるモジュール．全ての実験の `train.py` はこのモジュールで保存先を決める．

保存先は次の形である（`results` は `--output-root` の既定値）．

    results/{データセット}/{手法間で共通の条件}/{手法}/{シード}/
    results/{データセット}/{手法間で共通の条件}/epoch_time/{手法}/rep{計測の回}/   （1エポックの時間の計測）

- データセット：`mushroom`，`a9a`，`cifar10`，`imagewoof`．
- 手法間で共通の条件：
  - Mushroom：`{サンプリング方式}_rho{ρ}`（例：`random_reshuffle_rho298.4`．$ \eta $ はシードごとに異なるため含めない）．
  - a9a：`{損失}_{サンプリング方式}_eta{η}`（例：`bce_random_reshuffle_eta8.543689e-02`）．
  - CIFAR-10・ImageWoof：`bs{ミニバッチサイズ}_lr{学習率}_lambda{正則化係数}`（例：`bs128_lr0.001_lambda0.0005`）．
- 手法：`{手法}_{スナップショット}_{内側ループの開始点}`．スナップショットは random，final，average，開始点は
  reset（`inner_start="snapshot"`），continue（`inner_start="last_iterate"`）である．final は reset と continue が
  同じ計算になるため開始点を書かない（`SVRG_final`）．ASA-SVRG のスナップショットは常に average なので書かない
  （`ASA-SVRG_reset`）．SGD は `SGD`．
- エポック数は保存先に含めない（手法ごとに異なり，`config.json` に記録する）．保存先に既に指定以上の
  エポック数の結果があれば，その条件は学習しない．
"""

import os

# 内側ループの開始点（プログラム中の値 -> 保存先の表記）
START_NAMES = {"snapshot": "reset", "last_iterate": "continue"}

# 画像分類（CIFAR-10・ImageWoof）の実験での手法名 -> (手法, スナップショット)
IMAGE_METHODS = {
    "SGD": ("SGD", None),
    "SVRG": ("SVRG", "random"),
    "SVRG_final": ("SVRG", "final"),
    "SVRG_average": ("SVRG", "average"),
    "NFG_SVRG": ("NFG-SVRG", "random"),
    "NFG_SVRG_final": ("NFG-SVRG", "final"),
    "ASA_SVRG": ("ASA-SVRG", "average"),
}
# 凸の問題（Mushroom・a9a）の実験での手法名 -> (手法, スナップショット)．SVRG・NFG_SVRG は final である
CONVEX_METHODS = {
    "SGD": ("SGD", None),
    "SVRG": ("SVRG", "final"),
    "NFG_SVRG": ("NFG-SVRG", "final"),
    "SVRG_random": ("SVRG", "random"),
    "NFG_SVRG_random": ("NFG-SVRG", "random"),
    "SVRG_average": ("SVRG", "average"),
    "ASA_SVRG": ("ASA-SVRG", "average"),
}


def method_label(algorithm: str, snapshot, inner_start) -> str:
    """
    概要: 手法・スナップショット・内側ループの開始点から，保存先の手法のディレクトリ名を作る．
    引数: algorithm (str)．"SGD"，"SVRG"，"NFG-SVRG"，"ASA-SVRG"．snapshot (str or None)．"random"，"final"，"average"．
        inner_start (str or None)．"snapshot"（reset）または "last_iterate"（continue）．
    戻り値: label (str)．例："SVRG_random_reset"，"SVRG_final"，"ASA-SVRG_continue"，"SGD"．
    """
    if algorithm == "SGD":
        return "SGD"
    if snapshot == "final":
        return f"{algorithm}_final"
    start = START_NAMES[inner_start]
    if algorithm == "ASA-SVRG":
        return f"ASA-SVRG_{start}"
    return f"{algorithm}_{snapshot}_{start}"


def image_label(method: str, inner_start) -> str:
    """
    概要: 画像分類の実験の手法名と開始点から，手法のディレクトリ名を作る．
    引数: method (str)．`IMAGE_METHODS` のキー．inner_start (str or None)．
    戻り値: label (str)．
    """
    algorithm, snapshot = IMAGE_METHODS[method]
    return method_label(algorithm, snapshot, inner_start)


def convex_label(method: str, inner_start) -> str:
    """
    概要: 凸の問題（Mushroom・a9a）の実験の手法名と開始点から，手法のディレクトリ名を作る．
    引数: method (str)．`CONVEX_METHODS` のキー．inner_start (str or None)．
    戻り値: label (str)．
    """
    algorithm, snapshot = CONVEX_METHODS[method]
    return method_label(algorithm, snapshot, inner_start)


def image_condition(batch_size: int, learning_rate: float, reg_lambda: float) -> str:
    """
    概要: 画像分類の実験の手法間で共通の条件のディレクトリ名を作る．
    引数: batch_size (int)．learning_rate (float)．reg_lambda (float)．
    戻り値: name (str)．例："bs128_lr0.001_lambda0.0005"．
    """
    return f"bs{batch_size}_lr{learning_rate}_lambda{reg_lambda}"


def mushroom_condition(sampling: str, target_rho: float) -> str:
    """
    概要: Mushroom の実験の手法間で共通の条件のディレクトリ名を作る．学習率 $ \\eta $ はシードごとに異なる
        （定数をシードの学習データから求める）ため含めず，`config.json` に記録する．
    引数: sampling (str)．target_rho (float)．目標の縮小率 $ \\rho $．
    戻り値: name (str)．例："random_reshuffle_rho298.4"．
    """
    return f"{sampling}_rho{target_rho}"


def a9a_condition(loss: str, sampling: str, eta: float) -> str:
    """
    概要: a9a の実験の手法間で共通の条件のディレクトリ名を作る．
    引数: loss (str)．"mse" または "bce"．sampling (str)．eta (float)．学習率．
    戻り値: name (str)．例："bce_random_reshuffle_eta8.543689e-02"．
    """
    return f"{loss}_{sampling}_eta{eta:.6e}"


def run_dir(output_root: str, dataset: str, condition: str, label: str, seed: int) -> str:
    """
    概要: 1つの試行の保存先を返す．
    引数: output_root (str)．結果のルート（既定は `results`）．dataset (str)．condition (str)．label (str)．seed (int)．
    戻り値: path (str)．`{output_root}/{dataset}/{condition}/{label}/{seed}`．
    """
    return os.path.join(output_root, dataset, condition, label, str(seed))


def epoch_time_dir(output_root: str, dataset: str, condition: str, label: str, repeat: int) -> str:
    """
    概要: 1エポックの時間の計測の1回分の保存先を返す．
    引数: output_root (str)．dataset (str)．condition (str)．label (str)．repeat (int)．計測の回．
    戻り値: path (str)．`{output_root}/{dataset}/{condition}/epoch_time/{label}/rep{repeat}`．
    """
    return os.path.join(output_root, dataset, condition, "epoch_time", label, f"rep{repeat}")
