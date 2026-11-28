"""
CIFAR-10・ミニバッチ32・512（4.4節，付録B.2．表IX・X，図B-3・B-4）：ASA-SVRG（reset）を実行する（学習率0.001，
エポック数はミニバッチ32 で12，512 で192，5シード）．SVRG・NFG-SVRG（random，reset）も実行する（論文には載せていない）．
結果は `results/cifar10/bs{B}_lr0.001_lambda0.0005/{手法}/{シード}/` に保存する．

実行方法（リポジトリのルートで）:
    # 全ての条件を実行する（保存済みの試行は飛ばす）
    python experiments/cifar10/asa_reset_bs32_512/train.py --workers 10
    # 1つの構成を短く実行し，保存されている結果と比べる（結果は /tmp/rerun に書く）
    python experiments/cifar10/asa_reset_bs32_512/train.py --methods ASA_SVRG --batch-sizes 512 --seeds 0 --epochs 2 --workers 1 --output-root /tmp/rerun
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

from e0_runner import run_main  # noqa: E402

EXPERIMENT_NAME = "ex004_appb_cifar10_alexnet_layernorm"
NORM_TYPE = "layernorm"
SPEC = {
    "experiment": EXPERIMENT_NAME,
    "methods": ["SVRG", "NFG_SVRG", "ASA_SVRG"],
    "seeds": [0, 1, 2, 3, 4],
    "learning_rate": 0.001,
    "epochs_by_batch_size": {32: 12, 512: 192},
    "inner_starts": ["snapshot"],
    "reg_lambda": 5e-4,
    # 保存先は results/cifar10/{共通の条件}/{手法}/{シード}（common/result_layout.py）
    "dataset": "cifar10",
    "output_root": os.path.join(_REVIEW_ROOT, "results"),
    "workers": 10,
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
    戻り値: problem (dict)．`vr_image_training.run_variance_reduced` の引数 `problem`．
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
