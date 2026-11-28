"""
ImageWoof（4.4節，付録B.3．表IX・X，図B-5・B-6）：ResNet18（LayerNorm）を学習率0.001，ミニバッチ32・128・512で学習する．

SGD（ミニバッチ32・512．512 はエポック数を他の手法の2倍）と，SVRG・NFG-SVRG（random）と ASA-SVRG（ミニバッチ32・512．
ミニバッチ128 は SVRG・NFG-SVRG のみ）を実行する．分散縮小法の内側ループの開始点は continue である．ミニバッチ128 の SGD と
ASA-SVRG は `imagewoof/walltime_bs128` で実行する．
結果は `results/imagewoof/bs{B}_lr0.001_lambda0.0005/{手法}/{シード}/` に保存する．

実行方法（リポジトリのルートで）:
    # 全ての条件を実行する（コマンドライン引数は無い．保存済みの試行は飛ばす）
    python experiments/imagewoof/batch_sizes/train.py

このプログラムは results/ に直接書く．試行をやり直す場合は，該当する試行のディレクトリを results/ から移してから実行する．
"""

import itertools
import json
import multiprocessing
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

_PROGRAMS_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROJECT_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "experiments", "common"))
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from machine_learning_utils import ResultLogger, set_seed  # noqa: E402
import result_layout  # noqa: E402
from optimizers import ASASVRG, NFGSVRG, SGD, SVRG  # noqa: E402

from data import load_dataloader  # noqa: E402
from model import (  # noqa: E402
    ResNet18LayerNorm,
    load_model,
    loss_func,
    metrics_func,
    set_model_params,
)

EXPERIMENT_NAME = "ex0051_imagewoof_resnet18_bs128_longrun"
# 保存先は results/imagewoof/bs{B}_lr{η}_lambda{λ}/{手法}/{シード}（common/result_layout.py）．
# 分散縮小法は全て random スナップショット・continue（内側ループを前の内側ループの最終点から始める）である
OUTPUT_ROOT = os.path.join(_PROJECT_ROOT, "results")

SEEDS = [0, 1, 2, 3, 4]
METHODS = ["SGD", "SVRG", "NFG_SVRG", "ASA_SVRG"]
REG_LAMBDA = 5e-4
NUM_CLASSES = 10
NEAR_CHANCE_TOLERANCE = 0.03  # チャンスレベル(0.1)の±0.03，本実験の10クラス設定向け

# ミニバッチサイズごとの学習率とエポック数．エポック数は，ミニバッチ128 の128エポックと総イテレーション数がほぼ等しくなるように定める
# （学習率 0.0001 の条件は結果を公開していないため，`_is_published_task` で実行しない）
CONDITIONS = [
    {"batch_size": 128, "learning_rate": 0.001, "epochs": 128},
    {"batch_size": 128, "learning_rate": 0.0001, "epochs": 128},
    {"batch_size": 512, "learning_rate": 0.001, "epochs": 505},
    {"batch_size": 32, "learning_rate": 0.001, "epochs": 33},
]

# ミニバッチ128・学習率0.001 の条件の値
BATCH_SIZE = CONDITIONS[0]["batch_size"]
LEARNING_RATE = CONDITIONS[0]["learning_rate"]
EPOCHS = CONDITIONS[0]["epochs"]

# SGD のエポック数を他の手法の2倍にした学習（ミニバッチ512・学習率0.001）．
_CONDITION_B = next(c for c in CONDITIONS if c["batch_size"] == 512)
SGD_DOUBLE_EPOCH_CONDITION = {
    "batch_size": _CONDITION_B["batch_size"],
    "learning_rate": _CONDITION_B["learning_rate"],
    "epochs": _CONDITION_B["epochs"] * 2,
}

# --- プラトー判定：窓幅と3指標の閾値 ---
PLATEAU_WINDOW = 10
PLATEAU_THRESHOLD_RELATIVE_CHANGE = 0.02  # 隣接相対変化の最大値
PLATEAU_THRESHOLD_NET_CHANGE = 0.02  # 末尾区間の正味相対変化量
PLATEAU_THRESHOLD_REGRESSION_SLOPE = 0.001  # 末尾区間の相対線形回帰傾き（1エポックあたり）

_VARIANCE_REDUCED_OPTIMIZER_CLASSES = {
    "SVRG": SVRG,
    "NFG_SVRG": NFGSVRG,
    "ASA_SVRG": ASASVRG,
}


def hp_name(lr: float, batch_size: int, epochs: int) -> str:
    """
    概要: ハイパーパラメータ条件名（ディレクトリ名）を構築する．Stage A/Bと同一の命名規則
        を用いることで，接続確認（同一条件の比較）を行いやすくする．
    引数:
        lr (float)．学習率．
        batch_size (int)．ミニバッチサイズ．
        epochs (int)．エポック数．
    戻り値: name (str)．
    """
    return f"lr{lr}_bs{batch_size}_lambda{REG_LAMBDA}_epochs{epochs}"


def is_stuck_near_chance(accuracies, num_classes: int, window: int = 3, tolerance: float = NEAR_CHANCE_TOLERANCE) -> bool:
    """
    概要: 末尾 `window` エポックの分類精度がすべてチャンスレベル（$ 1/\\text{num\\_classes} $）
        付近に留まっているかを判定する．NaNにはならないがモデルが実質的に機能不全に陥る
        「見えない崩壊」の検出に用いる（Stage A/Bと同一実装）．
    引数:
        accuracies (Sequence[float])．エポックごとの分類精度の列．
        num_classes (int)．クラス数．
        window (int) = 3．判定に用いる末尾のエポック数．
        tolerance (float) = 0.03．チャンスレベルからの許容乖離幅．
    戻り値: stuck (bool)．
    """
    if len(accuracies) < window:
        return False
    chance = 1.0 / num_classes
    tail = accuracies[-window:]
    return all(abs(a - chance) <= tolerance for a in tail)


def compute_trailing_relative_change(values, window: int) -> float:
    """
    概要: 数値列の末尾 `window` 個について，隣接する値の間の相対変化 $ |v^{(t)}-v^{(t-1)}|/|v^{(t-1)}| $ の最大値を計算する．各ステップの変化が小さくても，
        複数エポックにわたる緩やかな単調増加は検出できない．
    引数:
        values (Sequence[float])．時系列の数値列．
        window (int)．末尾から何個の値を対象にするか．`window + 1` 個以上の要素が必要．
    戻り値: max_relative_change (float)．非有限値を含む場合は `float("inf")`．
    """
    tail = np.asarray(values[-(window + 1):], dtype=np.float64)
    if not np.all(np.isfinite(tail)):
        return float("inf")
    diffs = np.abs(tail[1:] - tail[:-1])
    denom = np.abs(tail[:-1])
    denom = np.where(denom == 0.0, np.finfo(np.float64).eps, denom)
    return float(np.max(diffs / denom))


def compute_trailing_net_change(values, window: int) -> float:
    """
    概要: 数値列の末尾 `window` エポック区間について，区間の始点（$ t=T-W $）と終点（$ t=T $）の値の相対差 $ |v^{(T)}-v^{(T-W)}|/|v^{(T-W)}| $
        を計算する．隣接ステップの変化が小さくても，区間全体での正味の変化が大きい「緩やかな単調増加」を検出するために用いる．
    引数:
        values (Sequence[float])．時系列の数値列．
        window (int)．区間の長さ．`window + 1` 個以上の要素が必要．
    戻り値: net_relative_change (float)．非有限値を含む場合は `float("inf")`．
    """
    tail = np.asarray(values[-(window + 1):], dtype=np.float64)
    if not np.all(np.isfinite(tail)):
        return float("inf")
    v_start, v_end = tail[0], tail[-1]
    denom = abs(v_start) if v_start != 0.0 else np.finfo(np.float64).eps
    return float(abs(v_end - v_start) / denom)


def compute_trailing_regression_slope(values, window: int) -> float:
    """
    概要: 数値列の末尾 `window + 1` 個の値に対し，エポック番号を説明変数とする単純な最小二乗の線形回帰を当てはめ，得られた傾き（1エポックあたりの変化量）を区間内の値の絶対値の平均で正規化した相対傾きを計算する．
        振動を含むデータに対しても，末尾区間全体のトレンドをロバストに検出できる．
    引数:
        values (Sequence[float])．時系列の数値列．
        window (int)．区間の長さ．`window + 1` 個以上の要素が必要．
    戻り値: relative_slope (float)．1エポックあたりの相対変化量．非有限値を含む場合は
        `float("inf")`．
    """
    tail = np.asarray(values[-(window + 1):], dtype=np.float64)
    if not np.all(np.isfinite(tail)):
        return float("inf")
    x = np.arange(len(tail), dtype=np.float64)
    slope, _ = np.polyfit(x, tail, 1)
    mean_abs = np.mean(np.abs(tail))
    denom = mean_abs if mean_abs != 0.0 else np.finfo(np.float64).eps
    return float(slope / denom)


def is_plateaued(values, window: int = PLATEAU_WINDOW) -> dict:
    """
    概要: 3指標（隣接相対変化，正味変化量，線形回帰の相対傾きの絶対値）を全て算出し，いずれか1つでも対応する閾値を超える場合は全体として「未プラトー」と判定する．
    引数:
        values (Sequence[float])．時系列の数値列（例：エポックごとの分類精度）．
        window (int) = `PLATEAU_WINDOW`．
    戻り値: result (dict)．
        {"relative_change": float, "net_change": float, "regression_slope": float,
         "plateaued": bool}．`values` の長さが `window + 1` 未満の場合は
        `plateaued=False`，各指標は `float("nan")` とする．
    """
    if len(values) < window + 1:
        return {
            "relative_change": float("nan"),
            "net_change": float("nan"),
            "regression_slope": float("nan"),
            "plateaued": False,
        }
    relative_change = compute_trailing_relative_change(values, window)
    net_change = compute_trailing_net_change(values, window)
    regression_slope = compute_trailing_regression_slope(values, window)
    plateaued = (
        relative_change < PLATEAU_THRESHOLD_RELATIVE_CHANGE
        and net_change < PLATEAU_THRESHOLD_NET_CHANGE
        and abs(regression_slope) < PLATEAU_THRESHOLD_REGRESSION_SLOPE
    )
    return {
        "relative_change": relative_change,
        "net_change": net_change,
        "regression_slope": regression_slope,
        "plateaued": plateaued,
    }


def iteration(model, inputs, teacher_signals, reg_lambda, optimizer, snapshot_model=None) -> dict:
    """
    概要: 1つのミニバッチのデータを学習する関数．`snapshot_model` が指定される場合（SVRG系
        手法），同一ミニバッチに対して `model`（現在のパラメータ $ w_s^k $）と
        `snapshot_model`（スナップショット $ z_s $）の双方でforward／backwardを実行し，
        2種類の勾配を用いて `optimizer.step(grad_at_snapshot)` を呼び出す．`snapshot_model`
        が `None` の場合（SGD），通常のforward／backward／`optimizer.step()` を実行する．
    引数:
        model (torch.nn.Module)．
        inputs (torch.Tensor)，形状 (B, 3, 224, 224)．入力画像．
        teacher_signals (torch.Tensor)，形状 (B,)．教師ラベル．
        reg_lambda (float)．L2正則化係数．
        optimizer (torch.optim.Optimizer)．
        snapshot_model (torch.nn.Module) = None．SVRG系手法のスナップショットを保持するモデル．
    戻り値: metrics_to_value (dict)．{"loss": ..., "accuracy": ...}．
    """
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = loss_func(outputs, teacher_signals, model, reg_lambda)
    loss.backward()

    if snapshot_model is not None:
        snapshot_model.zero_grad()
        snapshot_outputs = snapshot_model(inputs)
        snapshot_loss = loss_func(snapshot_outputs, teacher_signals, snapshot_model, reg_lambda)
        snapshot_loss.backward()
        grad_at_snapshot = [p.grad.detach().clone() for p in snapshot_model.parameters()]
        optimizer.step(grad_at_snapshot)
    else:
        optimizer.step()

    metrics = metrics_func(outputs, teacher_signals)
    metrics["loss"] = loss.item()
    return metrics


def train_epoch(model, dataloader, device, reg_lambda, optimizer, snapshot_model, desc="") -> None:
    """
    概要: 1エポック分の学習（内部ループ）を実行する．
    引数: `iteration` 参照．desc (str)．tqdmの進捗バーの説明文．
    戻り値: なし
    """
    for inputs, teacher_signals in tqdm(dataloader, desc=desc, leave=False):
        inputs = inputs.to(device)
        teacher_signals = teacher_signals.to(device)
        iteration(model, inputs, teacher_signals, reg_lambda, optimizer, snapshot_model)


def evaluate_epoch(model, dataloader, device, reg_lambda) -> dict:
    """
    概要: 1つのデータローダーの全データを（学習せず）評価する関数．
    引数: model, dataloader, device, reg_lambda．
    戻り値: metrics_to_value (dict)．1データあたりの評価・誤差の平均値の辞書．
    """
    total_metrics = {}
    total_count = 0
    with torch.no_grad():
        for inputs, teacher_signals in dataloader:
            inputs = inputs.to(device)
            teacher_signals = teacher_signals.to(device)
            outputs = model(inputs)
            loss = loss_func(outputs, teacher_signals, model, reg_lambda)
            batch_metrics = metrics_func(outputs, teacher_signals)
            batch_metrics["loss"] = loss.item()

            batch_size = inputs.shape[0]
            for key, value in batch_metrics.items():
                total_metrics[key] = total_metrics.get(key, 0.0) + value * batch_size
            total_count += batch_size

    return {key: value / total_count for key, value in total_metrics.items()}


def compute_full_gradient_and_metrics(model, dataloader, device, reg_lambda):
    """
    概要: データローダー全体に対するフル勾配，および同じ1回の走査で得られる誤差・分類精度の
        平均値をまとめて計算する．
    引数: model, dataloader, device, reg_lambda．
    戻り値:
        grads (list of torch.Tensor)．
        metrics (dict)．{"loss": ..., "accuracy": ...} の1データあたりの平均値．
    """
    accumulated_grads = [torch.zeros_like(p) for p in model.parameters()]
    total_metrics = {}
    total_count = 0

    for inputs, teacher_signals in dataloader:
        inputs = inputs.to(device)
        teacher_signals = teacher_signals.to(device)
        batch_size = inputs.shape[0]

        model.zero_grad()
        outputs = model(inputs)
        loss = loss_func(outputs, teacher_signals, model, reg_lambda)
        loss.backward()

        for acc, p in zip(accumulated_grads, model.parameters()):
            acc.add_(p.grad.detach(), alpha=batch_size)

        batch_metrics = metrics_func(outputs, teacher_signals)
        batch_metrics["loss"] = loss.item()
        for key, value in batch_metrics.items():
            total_metrics[key] = total_metrics.get(key, 0.0) + value * batch_size
        total_count += batch_size

    grads = [acc / total_count for acc in accumulated_grads]
    metrics = {key: value / total_count for key, value in total_metrics.items()}
    return grads, metrics


def compute_approx_error(snapshot_gradient, true_full_gradient) -> float:
    """
    概要: フル勾配の近似誤差 $ \\|e_s\\|^2 = \\|g_s - \\nabla f(z_s)\\|^2 $ を計算する．
    引数: snapshot_gradient, true_full_gradient (list of torch.Tensor)．
    戻り値: approx_error (float)．
    """
    return sum(
        torch.sum((g_s - g_true) ** 2).item()
        for g_s, g_true in zip(snapshot_gradient, true_full_gradient)
    )


def _save_if_best(model, test_accuracy, best_accuracy, target_dir):
    """
    概要: 検証用データに対する分類精度が過去最高を更新した場合，モデルの重みを保存する．
    引数: model, test_accuracy, best_accuracy, target_dir．
    戻り値: best_accuracy (float)．
    """
    if test_accuracy > best_accuracy:
        torch.save(model.state_dict(), os.path.join(target_dir, "best_model.pth"))
        return test_accuracy
    return best_accuracy


def save_checkpoint(
    target_dir, model, optimizer, train_dataloader, epoch, oracle_calls, elapsed_time,
    best_accuracy, snapshot_model=None, rng=None,
):
    """
    概要: 学習終了時点の状態を`checkpoint.pth`として保存する．SGDは`optimizer.state_dict()`のstateが空（`self.state`に何も追加しない実装のため），
        `snapshot_model`・`rng`は`None`のままでよい。
    引数:
        target_dir (str)．保存先ディレクトリ。
        model (torch.nn.Module)．現在のパラメータを保持するモデル（SVRG系手法では $ w_S^K $）。
        optimizer (torch.optim.Optimizer)．
        train_dataloader (torch.utils.data.DataLoader)．`shuffle=True`の`torch.Generator`を
            保持するデータローダー。
        epoch (int)．学習終了時点のエポック番号。
        oracle_calls (int)．累積オラクル呼び出し回数。
        elapsed_time (float)．累積`elapsed_time`。
        best_accuracy (float)．学習を通じての最高精度。
        snapshot_model (torch.nn.Module) = None．スナップショットモデル（SVRG系手法のみ，$ z_S $）。
        rng (numpy.random.Generator) = None．SVRG・NFG SVRGのスナップショット点選択用乱数生成器。
    戻り値: なし
    """
    checkpoint = {
        "epoch": epoch,
        "oracle_calls": oracle_calls,
        "elapsed_time": elapsed_time,
        "best_accuracy": best_accuracy,
        "model_state_dict": model.state_dict(),
        "snapshot_model_state_dict": snapshot_model.state_dict() if snapshot_model is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_extra_state": {
            "K": getattr(optimizer, "K", None),
            "_step_count": getattr(optimizer, "_step_count", None),
            "_target_k": getattr(optimizer, "_target_k", None),
        },
        "dataloader_generator_state": (
            train_dataloader.generator.get_state() if train_dataloader.generator is not None else None
        ),
        "numpy_rng_state": rng.bit_generator.state if rng is not None else None,
    }
    torch.save(checkpoint, os.path.join(target_dir, "checkpoint.pth"))


def load_checkpoint(target_dir: str) -> dict:
    """
    概要: `save_checkpoint`で保存したチェックポイントを読み込む．エポック数を増やす追試験
        （本オーダーの対象外，別オーダーで実施）が，モデル・Optimizer・乱数状態を復元する
        際に用いることを想定する。
    引数: target_dir (str)．チェックポイントが保存されているディレクトリ。
    戻り値: checkpoint (dict)．`save_checkpoint`が構築した辞書と同一のキーを持つ。
    """
    return torch.load(os.path.join(target_dir, "checkpoint.pth"), weights_only=False)


def run_sgd(target_dir, load_dataloader_func, eta, batch_size, reg_lambda, epochs, device, seed, logger):
    """
    概要: SGDによる学習を実行し，各エポック終了時の評価指標を `logger` に記録する．
    引数:
        target_dir (str)．結果保存先ディレクトリ．
        load_dataloader_func (func)．
        eta (float)．学習率．
        batch_size (int)．ミニバッチサイズ．
        reg_lambda (float)．L2正則化係数．
        epochs (int)．
        device (torch.device)．
        seed (int)．乱数シード．
        logger (ResultLogger)．
    戻り値: なし
    """
    train_dataloader, test_dataloader = load_dataloader_func(seed=seed, batch_size=batch_size)
    N_train = len(train_dataloader.dataset)

    model = load_model(ResNet18LayerNorm, seed=seed).to(device)
    optimizer = SGD(model.parameters(), lr=eta)

    oracle_calls = 0
    best_accuracy = -1.0

    train_metrics = evaluate_epoch(model, train_dataloader, device, reg_lambda)
    test_metrics = evaluate_epoch(model, test_dataloader, device, reg_lambda)
    logger(0, oracle_calls, 0.0, train_metrics["loss"], test_metrics["accuracy"], float("nan"))
    best_accuracy = _save_if_best(model, test_metrics["accuracy"], best_accuracy, target_dir)

    elapsed_time = 0.0
    desc = f"SGD bs={batch_size} eta={eta} seed={seed}"
    for epoch_index in tqdm(range(1, epochs + 1), desc=desc, leave=False):
        start_time = time.time()
        train_epoch(
            model, train_dataloader, device, reg_lambda, optimizer, snapshot_model=None,
            desc=f"{desc} ep{epoch_index}",
        )
        oracle_calls += N_train
        elapsed_time += time.time() - start_time

        start_time = time.time()
        train_metrics = evaluate_epoch(model, train_dataloader, device, reg_lambda)
        test_metrics = evaluate_epoch(model, test_dataloader, device, reg_lambda)
        elapsed_time += time.time() - start_time

        logger(
            epoch_index, oracle_calls, elapsed_time,
            train_metrics["loss"], test_metrics["accuracy"], float("nan"),
        )
        best_accuracy = _save_if_best(model, test_metrics["accuracy"], best_accuracy, target_dir)

        if not np.isfinite(train_metrics["loss"]):
            break

    save_checkpoint(
        target_dir, model, optimizer, train_dataloader, epoch_index, oracle_calls, elapsed_time,
        best_accuracy,
    )


def run_variance_reduced(
    method, target_dir, load_dataloader_func, eta, batch_size, reg_lambda, epochs, device, seed, logger
):
    """
    概要: SVRG系手法（SVRG，NFG SVRG，ASA-SVRG）による学習を実行し，各エポック終了時の
        評価指標を `logger` に記録する．SVRGのみ，スナップショット勾配 $ g_s $ が真のフル
        勾配であり，これを次エポックの学習に用いるため，その計算時間は `elapsed_time` に
        計上する．NFG SVRG・ASA-SVRGは評価指標（近似誤差）算出のためだけに真のフル勾配を
        計算するため，この計算時間は `elapsed_time` から除外する．
    引数:
        method (str)．"SVRG"，"NFG_SVRG"，"ASA_SVRG" のいずれか．
        target_dir (str)．結果保存先ディレクトリ．
        load_dataloader_func (func)．
        eta (float)．学習率．
        batch_size (int)．ミニバッチサイズ．
        reg_lambda (float)．L2正則化係数．
        epochs (int)．外部ループ数 $ S $．
        device (torch.device)．
        seed (int)．乱数シード．
        logger (ResultLogger)．
    戻り値: なし
    """
    assert method in _VARIANCE_REDUCED_OPTIMIZER_CLASSES

    train_dataloader, test_dataloader = load_dataloader_func(seed=seed, batch_size=batch_size)
    N_train = len(train_dataloader.dataset)
    K = len(train_dataloader)

    model = load_model(ResNet18LayerNorm, seed=seed).to(device)
    snapshot_model = load_model(ResNet18LayerNorm, seed=seed).to(device)

    OptimizerClass = _VARIANCE_REDUCED_OPTIMIZER_CLASSES[method]
    optimizer = OptimizerClass(model.parameters(), lr=eta, K=K)
    rng = np.random.default_rng(seed)

    oracle_calls = 0

    if method == "SVRG":
        snapshot_grad, train_metrics_0 = compute_full_gradient_and_metrics(
            snapshot_model, train_dataloader, device, reg_lambda
        )
        true_full_grad_0 = snapshot_grad
    else:
        snapshot_grad = optimizer.get_snapshot_gradient()  # g_0 = 0
        true_full_grad_0, train_metrics_0 = compute_full_gradient_and_metrics(
            snapshot_model, train_dataloader, device, reg_lambda
        )
    approx_error_0 = compute_approx_error(snapshot_grad, true_full_grad_0)

    best_accuracy = -1.0
    test_metrics = evaluate_epoch(snapshot_model, test_dataloader, device, reg_lambda)
    logger(0, oracle_calls, 0.0, train_metrics_0["loss"], test_metrics["accuracy"], approx_error_0)
    best_accuracy = _save_if_best(snapshot_model, test_metrics["accuracy"], best_accuracy, target_dir)

    if method == "SVRG":
        optimizer.set_snapshot_gradient(snapshot_grad)
        oracle_calls += N_train

    elapsed_time = 0.0
    desc_prefix = f"{method} bs={batch_size} eta={eta} seed={seed}"
    for epoch_index in tqdm(range(1, epochs + 1), desc=desc_prefix, leave=False):
        start_time = time.time()
        optimizer.begin_epoch(rng)
        train_epoch(
            model, train_dataloader, device, reg_lambda, optimizer, snapshot_model,
            desc=f"{desc_prefix} ep{epoch_index}",
        )
        oracle_calls += 2 * N_train

        optimizer.end_epoch()
        set_model_params(snapshot_model, optimizer.get_snapshot_params(), source_model=model)
        elapsed_time += time.time() - start_time

        if method == "SVRG":
            start_time = time.time()
            snapshot_grad, train_metrics = compute_full_gradient_and_metrics(
                snapshot_model, train_dataloader, device, reg_lambda
            )
            oracle_calls += N_train
            optimizer.set_snapshot_gradient(snapshot_grad)
            approx_error = 0.0
            elapsed_time += time.time() - start_time
        else:
            # 評価指標算出のためだけの診断的なフル勾配計算であり，elapsed_timeには計上しない．
            snapshot_grad = optimizer.get_snapshot_gradient()
            true_full_grad, train_metrics = compute_full_gradient_and_metrics(
                snapshot_model, train_dataloader, device, reg_lambda
            )
            approx_error = compute_approx_error(snapshot_grad, true_full_grad)

        start_time = time.time()
        test_metrics = evaluate_epoch(snapshot_model, test_dataloader, device, reg_lambda)
        elapsed_time += time.time() - start_time

        logger(
            epoch_index, oracle_calls, elapsed_time,
            train_metrics["loss"], test_metrics["accuracy"], approx_error,
        )
        best_accuracy = _save_if_best(snapshot_model, test_metrics["accuracy"], best_accuracy, target_dir)

        if not np.isfinite(train_metrics["loss"]):
            break

    save_checkpoint(
        target_dir, model, optimizer, train_dataloader, epoch_index, oracle_calls, elapsed_time,
        best_accuracy, snapshot_model=snapshot_model, rng=rng,
    )


def is_run_completed(target_dir: str, epochs: int) -> bool:
    """
    概要: 指定した条件の学習が既に正常終了しているか確認する．崩壊により打ち切った条件も
        完了済みとして扱う．
    引数: target_dir (str)．epochs (int)．
    戻り値: completed (bool)．
    """
    log_path = os.path.join(target_dir, "log.json")
    if not os.path.exists(log_path):
        return False
    try:
        logger = ResultLogger(log_path)
        recorded_epochs = logger["epoch"]
        # 保存先にエポック数を含めないため，指定以上のエポック数の記録があれば完了とみなす（短い再実行で保存済みの結果を上書きしない）
        if len(recorded_epochs) >= epochs + 1:
            return True
        train_loss = logger["train_loss"]
        return len(train_loss) > 0 and not np.isfinite(train_loss[-1])
    except (json.JSONDecodeError, OSError):
        return False


def run_single_experiment(args):
    """
    概要: 1つの (手法, バッチサイズ, 学習率, エポック数, Seed) の組に対する学習を実行し，結果を保存する．
    引数: args (tuple)．(method, batch_size, eta, epochs, seed) のタプル．
    戻り値: なし
    """
    method, batch_size, eta, epochs, seed = args
    torch.set_num_threads(1)

    name = hp_name(eta, batch_size, epochs)
    target_dir = result_layout.run_dir(
        OUTPUT_ROOT, "imagewoof", result_layout.image_condition(batch_size, eta, REG_LAMBDA),
        result_layout.image_label(method, None if method == "SGD" else "last_iterate"), seed)
    if is_run_completed(target_dir, epochs):
        print(f"[skip] {method}/{name}/{seed} は既に完了しています．", flush=True)
        return

    os.makedirs(target_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    logger = ResultLogger()
    logger.set_names("epoch", "oracle_calls", "elapsed_time", "train_loss", "test_accuracy", "approx_error")

    if method == "SGD":
        run_sgd(target_dir, load_dataloader, eta, batch_size, REG_LAMBDA, epochs, device, seed, logger)
    else:
        run_variance_reduced(
            method, target_dir, load_dataloader, eta, batch_size, REG_LAMBDA, epochs, device, seed, logger
        )

    logger.save(os.path.join(target_dir, "log.json"))

    train_dataloader, test_dataloader = load_dataloader(seed=seed, batch_size=batch_size)
    config = {
        "experiment": EXPERIMENT_NAME,
        "method": method,
        "seed": seed,
        "learning_rate": eta,
        "batch_size": batch_size,
        "reg_lambda": REG_LAMBDA,
        "epochs": epochs,
        "K": len(train_dataloader),
        "total_iterations": epochs * len(train_dataloader),
        "N_train": len(train_dataloader.dataset),
        "N_test": len(test_dataloader.dataset),
        "num_classes": NUM_CLASSES,
        "collapsed": len(logger["train_loss"]) < epochs + 1,
    }
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"[done] {method}/{name}/{seed}", flush=True)


def _build_tasks(batch_size: int) -> list:
    """
    概要: `CONDITIONS`の中から指定したバッチサイズの条件のみを対象に，×`METHODS`×`SEEDS`のタスクリストを構築する．
    引数: batch_size (int)．対象とするバッチサイズ。
    戻り値: tasks (list of tuple)．(method, batch_size, eta, epochs, seed) のリスト。
    """
    return [
        (method, cond["batch_size"], cond["learning_rate"], cond["epochs"], seed)
        for method, cond, seed in itertools.product(METHODS, CONDITIONS, SEEDS)
        if cond["batch_size"] == batch_size and _is_published_task(method, cond)
    ]


def _is_published_task(method: str, cond: dict) -> bool:
    """
    概要: 公開版で実行する条件かを判定する．次の条件は実行しない．
        - 学習率 0.0001 の条件（結果を公開していない）．
        - ミニバッチ128 の SGD と ASA-SVRG：同じ条件の試行を imagewoof/walltime_bs128 で行う（論文はそちらを使う）．
        - ミニバッチ512 の SGD（505エポック）：エポック数を倍にした学習（`_build_sgd_double_epoch_tasks`）で行う．
    引数: method (str)．cond (dict)．`CONDITIONS` の要素．
    戻り値: published (bool)．
    """
    if cond["learning_rate"] != 0.001:
        return False
    if cond["batch_size"] == 128 and method in ("SGD", "ASA_SVRG"):
        return False
    return not (cond["batch_size"] == 512 and method == "SGD")


def run_bs128_phase() -> None:
    """
    概要: ミニバッチ128 のタスクを8プロセスで並列に実行する．
    引数: なし
    戻り値: なし
    """
    ctx = multiprocessing.get_context("spawn")
    tasks_bs128 = _build_tasks(128)
    num_workers_bs128 = min(8, len(tasks_bs128))
    print(f"バッチサイズ128タスク数: {len(tasks_bs128)}，並列プロセス数: {num_workers_bs128}")
    with ctx.Pool(processes=num_workers_bs128) as pool:
        pool.map(run_single_experiment, tasks_bs128, chunksize=1)


def run_bs512_phase() -> None:
    """
    概要: ミニバッチ512 のタスクを4プロセスで並列に実行する（1プロセスの GPU メモリが大きいため並列数を減らす）．
    引数: なし
    戻り値: なし
    """
    ctx = multiprocessing.get_context("spawn")
    tasks_bs512 = _build_tasks(512)
    num_workers_bs512 = min(4, len(tasks_bs512))
    print(f"バッチサイズ512タスク数: {len(tasks_bs512)}，並列プロセス数: {num_workers_bs512}")
    with ctx.Pool(processes=num_workers_bs512) as pool:
        pool.map(run_single_experiment, tasks_bs512, chunksize=1)


def run_bs32_phase() -> None:
    """
    概要: ミニバッチ32 のタスクを8プロセスで並列に実行する．
    引数: なし
    戻り値: なし
    """
    ctx = multiprocessing.get_context("spawn")
    tasks_bs32 = _build_tasks(32)
    num_workers_bs32 = min(8, len(tasks_bs32))
    print(f"バッチサイズ32タスク数: {len(tasks_bs32)}，並列プロセス数: {num_workers_bs32}")
    with ctx.Pool(processes=num_workers_bs32) as pool:
        pool.map(run_single_experiment, tasks_bs32, chunksize=1)


def _build_sgd_double_epoch_tasks() -> list:
    """
    概要: SGD のエポック数を他の手法の2倍（ミニバッチ512 で1010エポック）にした学習のタスクを5シード分作る．
    引数: なし
    戻り値: tasks (list of tuple)．(method, batch_size, eta, epochs, seed) のリスト．
    """
    cond = SGD_DOUBLE_EPOCH_CONDITION
    return [
        ("SGD", cond["batch_size"], cond["learning_rate"], cond["epochs"], seed)
        for seed in SEEDS
    ]


def run_sgd_double_epoch_phase() -> None:
    """
    概要: SGD のエポック数を2倍にした学習（ミニバッチ512）を4プロセスで並列に実行する．
    引数: なし
    戻り値: なし
    """
    ctx = multiprocessing.get_context("spawn")
    tasks = _build_sgd_double_epoch_tasks()
    num_workers = min(4, len(tasks))
    print(f"SGD倍エポックタスク数: {len(tasks)}，並列プロセス数: {num_workers}")
    with ctx.Pool(processes=num_workers) as pool:
        pool.map(run_single_experiment, tasks, chunksize=1)


def main(
    run_bs128: bool = True, run_bs512: bool = True, run_bs32: bool = False,
    run_sgd_double: bool = False,
) -> None:
    """
    概要: ミニバッチ128・512・32 のタスクと，SGD のエポック数を2倍にした学習を，指定したものだけ実行する．
        完了済みの試行は `is_run_completed` により飛ばす．
    引数:
        run_bs128 (bool) = True．ミニバッチ128 のタスクを実行するか．
        run_bs512 (bool) = True．ミニバッチ512 のタスクを実行するか．
        run_bs32 (bool) = False．ミニバッチ32 のタスクを実行するか．
        run_sgd_double (bool) = False．SGD のエポック数を2倍にした学習を実行するか．
    戻り値: なし
    """
    for cond in CONDITIONS:
        print(
            f"バッチサイズ = {cond['batch_size']}, 学習率 = {cond['learning_rate']}, "
            f"epochs = {cond['epochs']}"
        )

    if run_bs128:
        run_bs128_phase()
    if run_bs512:
        run_bs512_phase()
    if run_bs32:
        run_bs32_phase()
    if run_sgd_double:
        run_sgd_double_epoch_phase()

    print("全ての学習が終了しました．")


if __name__ == "__main__":
    # 全てのフェーズ（バッチサイズ128・512・32 と SGD のエポック数を倍にした学習）を実行する．完了済みの条件は飛ばす．
    main(run_bs128=True, run_bs512=True, run_bs32=True, run_sgd_double=True)
