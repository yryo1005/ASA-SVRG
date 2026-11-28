r"""
CIFAR-10・ミニバッチ128（4.2節．図2，表VIII）：SVRG・NFG-SVRG（final）と SVRG（average，reset）を実行する
（学習率0.001，48外側ループ，5シード）．スナップショットと内側ループの軌跡のずれ $ \omega $ も記録する．
結果は `results/cifar10/bs128_lr0.001_lambda0.0005/{手法}/{シード}/` に保存する．

実行方法（リポジトリのルートで）:
    # 全ての条件を実行する（保存済みの試行は飛ばす）
    python experiments/cifar10/snapshot_factorial_bs128/train.py --workers 4
    # 1つの構成を短く実行し，保存されている結果と比べる（結果は /tmp/rerun に書く）
    python experiments/cifar10/snapshot_factorial_bs128/train.py --methods SVRG_final --seeds 0 --epochs 2 --workers 1 --output-root /tmp/rerun
    # 再実行の結果を results/ と比べる
    python tools/compare_logs.py --new-root /tmp/rerun --reference-root results
"""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

from e2_runner import run_main  # noqa: E402
from e2_training import METHODS  # noqa: E402

EXPERIMENT_NAME = "ex007_e2_cifar10_snapshot_gradient_factorial"
NORM_TYPE = "layernorm"
SPEC = {
    "experiment": EXPERIMENT_NAME,
    # 既定は論文で使う3構成．random スナップショット（SVRG，NFG_SVRG，ASA_SVRG）の reset は
    # cifar10/reset_continue_bs128 と同じ構成のため既定から除く（--methods で選べる）
    "methods": ["SVRG_final", "NFG_SVRG_final", "SVRG_average"],
    "method_choices": list(METHODS),
    "seeds": [0, 1, 2, 3, 4],
    "learning_rate": 0.001,
    "batch_size": 128,
    "epochs": 48,
    "reg_lambda": 5e-4,
    # 保存先は results/cifar10/{共通の条件}/{手法}/{シード}（common/result_layout.py）
    "dataset": "cifar10",
    "output_root": os.path.join(_REVIEW_ROOT, "results"),
    "workers": 4,
}


def _build_model(seed: int):
    """
    概要: 指定したシードでモデルを初期化する．
    引数: seed (int)．
    戻り値: model (torch.nn.Module)．
    """
    from model import AlexNetCIFARNorm, load_model

    return load_model(AlexNetCIFARNorm, seed=seed, norm_type=NORM_TYPE)


def build_problem() -> dict:
    """
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．並列実行の各プロセスで呼ぶ．
    引数: なし
    戻り値: problem (dict)．`e2_training.run_variance_reduced` の引数 `problem`．
    """
    from data import load_dataloader
    from model import loss_func, metrics_func

    return {
        "load_dataloader": load_dataloader,
        "build_model": _build_model,
        "loss_func": loss_func,
        "metrics_func": metrics_func,
        "reg_lambda": SPEC["reg_lambda"],
        "config_extra": {"dataset": "CIFAR-10", "model": "AlexNetCIFARNorm", "norm_type": NORM_TYPE},
    }


if __name__ == "__main__":
    from data import prepare_cache

    run_main(SPEC, build_problem, prepare_cache, __doc__)
