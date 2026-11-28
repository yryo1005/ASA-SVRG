"""
CIFAR-10 と ImageWoof のミニバッチサイズごとの設定（`NONCONVEX_SETTINGS`）と，最終のテスト精度・精度の変動の計算（表IX・X）に
使う関数をまとめたモジュール．

`NONCONVEX_SETTINGS` の各要素は (データセット名, 開発時の実験名, $ N_{\\mathrm{train}} $, ミニバッチサイズ, 開発時の条件名,
開発時の SGD の条件名, 計算予算 $ \\#\\mathrm{grad}/N $) である．公開版の図表は，このうちデータセット名，$ N_{\\mathrm{train}} $，
ミニバッチサイズ，計算予算だけを使い，結果の場所は `fig_batch_sizes.method_dir` が決める．
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grad_count import grad_per_n  # noqa: E402  SVRG 系の評価点を 3s に換算する

# 論文の図と同一の条件（ミニバッチサイズと計算予算）．
# SGD は図と同様に，エポック数を延長した条件のログを用いる（replace_SGD_result と同一の規則）．
NONCONVEX_SETTINGS = [
    # (データセット名, 実験ディレクトリ, N_train, ミニバッチサイズ, 共通条件, SGD条件, 計算予算)
    ("CIFAR-10", "cifar10/batch_sizes", 50000, 32,
     "lr0.001_bs32_normlayernorm_lambda0.0005_epochs12",
     "lr0.001_bs32_normlayernorm_lambda0.0005_epochs24", 20),
    ("CIFAR-10", "cifar10/batch_sizes", 50000, 128,
     "lr0.001_bs128_normlayernorm_lambda0.0005_epochs48",
     "lr0.001_bs128_normlayernorm_lambda0.0005_epochs96", 90),
    ("CIFAR-10", "cifar10/batch_sizes", 50000, 512,
     "lr0.001_bs512_normlayernorm_lambda0.0005_epochs192",
     "lr0.001_bs512_normlayernorm_lambda0.0005_epochs384", 350),
    ("ImageWoof", "imagewoof/batch_sizes", 9025, 32,
     "lr0.001_bs32_lambda0.0005_epochs33",
     "lr0.001_bs32_lambda0.0005_epochs33", 30),
    ("ImageWoof", "imagewoof/batch_sizes", 9025, 128,
     "lr0.001_bs128_lambda0.0005_epochs128",
     "lr0.001_bs128_lambda0.0005_epochs384", 200),
    ("ImageWoof", "imagewoof/batch_sizes", 9025, 512,
     "lr0.001_bs512_lambda0.0005_epochs505",
     "lr0.001_bs512_lambda0.0005_epochs1010", 1000),
]
METHODS = ["SGD", "SVRG", "NFG_SVRG", "ASA_SVRG"]
METHOD_LABELS = {"SGD": "SGD", "SVRG": "SVRG", "NFG_SVRG": "NFG-SVRG", "ASA_SVRG": "ASA-SVRG"}


def load_logs(method_dir):
    """
    概要: 1つの手法・条件のディレクトリから，全シードの log.json を読み込む．
    引数:
        method_dir (str)．{outputs}/{実験}/{手法}/{条件} のパス．
    戻り値:
        logs (dict[int, dict])．シード番号をkey，ログ（指標名 -> list）をvalueとする辞書．
    """
    logs = {}
    for seed_name in sorted(os.listdir(method_dir)):
        log_path = os.path.join(method_dir, seed_name, "log.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                logs[int(seed_name)] = json.load(f)
    return logs


def accuracy_within_budget(log, n_train, budget, planned_epochs):
    """
    概要: #grad/N が計算予算以下となる最後の評価時点の検証精度を取り出す．打切られた試行では，
        打切り時点（記録された最後の評価）の値を用いる．
    引数:
        log (dict)．1シード分のログ．
        n_train (int)．学習データ数．
        budget (float)．#grad/N の計算予算．
        planned_epochs (int)．予定していた外部ループ数（条件名の epochs）．
    戻り値:
        (accuracy, grad_n, terminated) (tuple[float, float, bool])．
        terminated は，学習損失が非有限となり予定のエポック数より前に打切られた場合に True．
    """
    grad_n = list(grad_per_n(log["oracle_calls"], n_train))
    index = max(i for i, g in enumerate(grad_n) if g <= budget + 1e-9)
    terminated = len(log["epoch"]) < planned_epochs + 1
    return log["test_accuracy"][index], grad_n[index], terminated


def mean_abs_accuracy_change(log, n_train, budget):
    """
    概要: 学習後半（#grad/N が予算の1/2以上，予算以下）における，連続する評価時点の間の
        検証精度の変化量 |a_s - a_{s-1}| の平均を計算する．
    引数:
        log (dict)．1シード分のログ．
        n_train (int)．学習データ数．
        budget (float)．#grad/N の計算予算．
    戻り値:
        mean_change (float)．対象区間に評価点が2つ未満の場合は NaN．
    """
    grad_n = list(grad_per_n(log["oracle_calls"], n_train))
    acc = log["test_accuracy"]
    pairs = [
        abs(acc[i] - acc[i - 1])
        for i in range(1, len(acc))
        if budget / 2 <= grad_n[i - 1] and grad_n[i] <= budget + 1e-9
    ]
    pairs = [p for p in pairs if math.isfinite(p)]
    return sum(pairs) / len(pairs) if pairs else float("nan")
