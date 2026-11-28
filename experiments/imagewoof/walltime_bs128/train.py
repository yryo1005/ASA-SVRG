"""
ImageWoof・ミニバッチ128（4.3節．図3，表IX〜XI）：SGD，SVRG（final），NFG-SVRG（final），ASA-SVRG（reset，continue）の5条件を，
シードごとに1周ずつ交互に1プロセスで実行し，学習の時間を記録する（学習率0.001，5シード，#grad/N の予算は200）．
結果は `results/imagewoof/bs128_lr0.001_lambda0.0005/{手法}/{シード}/` に保存する．

条件（--conditions）：SGD，SVRG_final，NFG_SVRG_final，ASA_SVRG_continue，ASA_SVRG_reset．
--idle-mib：GPU のメモリ使用量がこの値［MiB］以下になるまで待ってから各試行を始める（他の計算と時間の計測が重ならないようにする）．

実行方法（リポジトリのルートで）:
    # 全ての条件を実行する（保存済みの試行は飛ばす）
    python experiments/imagewoof/walltime_bs128/train.py
    # 1つの構成を短く実行し，保存されている結果と比べる（結果は /tmp/rerun に書く）
    python experiments/imagewoof/walltime_bs128/train.py --conditions ASA_SVRG_continue --seeds 0 --epochs 2 --output-root /tmp/rerun
    # 再実行の結果を results/ と比べる
    python tools/compare_logs.py --new-root /tmp/rerun --reference-root results
"""

import argparse
import datetime
import json
import multiprocessing
import os
import subprocess
import sys
import time
import traceback

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROGRAMS_DIR = os.path.dirname(os.path.dirname(_THIS_DIR))
_REVIEW_ROOT = os.path.dirname(_PROGRAMS_DIR)
sys.path.insert(0, os.path.join(_PROGRAMS_DIR, "common"))
sys.path.insert(0, _THIS_DIR)

from e0_runner import MAX_ROUNDS, _init_cuda  # noqa: E402
import result_layout  # noqa: E402

EXPERIMENT_NAME = "ex016_imagewoof_bs128_walltime"
# 条件名 → (手法, 内側ループの開始点, エポック数)．並びが1周の中の実行順である．
CONDITIONS = {
    "SGD": ("SGD", "none", 200),
    "SVRG_final": ("SVRG_final", "snapshot", 67),
    "NFG_SVRG_final": ("NFG_SVRG_final", "snapshot", 100),
    "ASA_SVRG_continue": ("ASA_SVRG", "last_iterate", 100),
    "ASA_SVRG_reset": ("ASA_SVRG", "snapshot", 100),
}
SPEC = {
    "experiment": EXPERIMENT_NAME,
    "seeds": [0, 1, 2, 3, 4],
    "learning_rate": 0.001,
    "batch_size": 128,
    "reg_lambda": 5e-4,
    # 保存先は results/imagewoof/{共通の条件}/{手法}/{シード}（common/result_layout.py）
    "output_root": os.path.join(_REVIEW_ROOT, "results"),
}


def _build_model(seed: int):
    """
    概要: 指定したシードで ResNet18（LayerNorm）を初期化する．
    引数: seed (int)．
    戻り値: model (torch.nn.Module)．
    """
    from model import ResNet18LayerNorm, load_model

    return load_model(ResNet18LayerNorm, seed=seed)


def build_problem() -> dict:
    """
    概要: 問題の定義（データ，モデル，損失，評価指標）を辞書にまとめる．各プロセスで呼ぶ．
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
        "config_extra": {"dataset": "ImageWoof (imagewoof2-320)", "model": "ResNet18LayerNorm"},
    }


def build_tasks(conditions, seeds, output_root: str, epochs_override: int = None) -> list:
    """
    概要: 試行を，シードごとに条件を `conditions` の順に並べた順序で作る．
    引数:
        conditions (list of str)．`CONDITIONS` のキー．この順に1周の中で実行する．
        seeds (list of int)．周回（シード）の順．
        output_root (str)．結果の保存先のルート．
        epochs_override (int or None)．指定すると全ての条件のエポック数をこの値にする（確認用）．
    戻り値: tasks (list of dict)．`target_dir` は `result_layout.run_dir` の規則
        （`{output_root}/imagewoof/{共通の条件}/{手法}/{seed}`）による．
    """
    tasks = []
    for seed in seeds:
        for condition in conditions:
            method, inner_start, epochs = CONDITIONS[condition]
            epochs = epochs if epochs_override is None else epochs_override
            tasks.append({
                "experiment": EXPERIMENT_NAME,
                "condition": condition,
                "method": method,
                "inner_start": None if method == "SGD" else inner_start,
                "seed": seed,
                "run_config": {"learning_rate": SPEC["learning_rate"], "batch_size": SPEC["batch_size"],
                               "epochs": epochs, "record_omega": False},
                "target_dir": result_layout.run_dir(
                    output_root, "imagewoof",
                    result_layout.image_condition(SPEC["batch_size"], SPEC["learning_rate"], SPEC["reg_lambda"]),
                    result_layout.image_label(method, None if method == "SGD" else inner_start), seed),
            })
    return tasks


def gpu_memory_used_mib() -> int:
    """
    概要: `nvidia-smi` で GPU のメモリ使用量を取得する．
    引数: なし
    戻り値: used (int)．[MiB]．取得できない場合は -1．
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return -1


def wait_for_idle_gpu(idle_mib: int, poll_seconds: int = 60) -> None:
    """
    概要: GPU のメモリ使用量が `idle_mib` 以下になるまで待つ（他の学習が終わるのを待つ）．
    引数: idle_mib (int)．[MiB]．poll_seconds (int) = 60．
    戻り値: なし
    """
    while True:
        used = gpu_memory_used_mib()
        if 0 <= used <= idle_mib:
            return
        print(f"GPU のメモリ使用量 {used} MiB．他のプロセスの終了を待つ．", flush=True)
        time.sleep(poll_seconds)


def _now() -> str:
    """
    概要: 現在時刻を秒までの ISO 形式の文字列で返す．
    引数: なし
    戻り値: text (str)．
    """
    return datetime.datetime.now().isoformat(timespec="seconds")


def finalize_run(task: dict, started_at: str, finished_at: str) -> None:
    """
    概要: 試行の終了後に，`config.json` に条件名と開始・終了時刻を加え，`best_model.pth` を削除する．
    引数: task (dict)．started_at (str)．finished_at (str)．
    戻り値: なし
    """
    config_path = os.path.join(task["target_dir"], "config.json")
    with open(config_path) as f:
        config = json.load(f)
    config.update({"condition": task["condition"], "started_at": started_at, "finished_at": finished_at})
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
    model_path = os.path.join(task["target_dir"], "best_model.pth")
    if os.path.exists(model_path):
        os.remove(model_path)


class _Worker:
    """
    概要: 新しいプロセスで1つの試行を実行する呼び出し可能オブジェクト．
    """

    def __call__(self, task: dict) -> bool:
        """
        概要: CUDA を初期化し，1つの試行を計測しながら実行する．例外は表示して False を返す．
        引数: task (dict)．`build_tasks` が返すタスク．
        戻り値: success (bool)．
        """
        from timed_training import run_single_timed

        try:
            _init_cuda()
            started_at = _now()
            run_single_timed(task, build_problem())
            finalize_run(task, started_at, _now())
            return True
        except Exception:  # noqa: BLE001  失敗した試行は main が再実行する
            print(f"[failed] {task['target_dir']}\n{traceback.format_exc()}", flush=True)
            return False


def run_task(task: dict, idle_mib: int, context) -> None:
    """
    概要: GPU が空くのを待ってから，1つの試行を新しいプロセスで実行する．
    引数: task (dict)．idle_mib (int)．context (multiprocessing.context.BaseContext)．
    戻り値: なし
    """
    wait_for_idle_gpu(idle_mib)
    print(f"[start] {_now()} seed{task['seed']} {task['condition']}", flush=True)
    with context.Pool(processes=1, maxtasksperchild=1) as pool:
        pool.map(_Worker(), [task])


def run_all(tasks: list, idle_mib: int, context) -> list:
    """
    概要: 全ての試行を順に実行し，全周回の後に失敗した試行を最大 `MAX_ROUNDS - 1` 回まで同じ順序で再実行する．
    引数: tasks (list of dict)．idle_mib (int)．context．
    戻り値: remaining (list of dict)．完了しなかった試行．
    """
    from vr_image_training import is_run_completed

    remaining = tasks
    for round_index in range(MAX_ROUNDS):
        for task in remaining:
            if not is_run_completed(task["target_dir"], task["run_config"]["epochs"]):
                run_task(task, idle_mib, context)
        remaining = [t for t in remaining if not is_run_completed(t["target_dir"], t["run_config"]["epochs"])]
        if not remaining:
            break
        print(f"[retry] 未完了の試行 {len(remaining)} 件を再実行します（{round_index + 2}回目）．", flush=True)
    return remaining


def parse_args(argv=None) -> argparse.Namespace:
    """
    概要: コマンドライン引数を解釈する．
    引数: argv (list of str) = None．`None` の場合は `sys.argv` を用いる．
    戻り値: args (argparse.Namespace)．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SPEC["seeds"])
    parser.add_argument("--epochs", type=int, default=None, help="確認用．全ての条件のエポック数を上書きする")
    parser.add_argument("--output-root", default=SPEC["output_root"])
    parser.add_argument("--idle-mib", type=int, default=2000, help="計測を開始してよい GPU のメモリ使用量の上限")
    return parser.parse_args(argv)


def main() -> None:
    """
    概要: データのキャッシュを準備し，全ての試行を1つずつ新しいプロセスで逐次に実行する．
    引数: なし
    戻り値: なし
    """
    from data import prepare_cache

    args = parse_args()
    prepare_cache()
    tasks = build_tasks(args.conditions, args.seeds, os.path.abspath(args.output_root), args.epochs)
    print(f"試行数: {len(tasks)}（逐次に実行）", flush=True)
    unfinished = run_all(tasks, args.idle_mib, multiprocessing.get_context("spawn"))
    if unfinished:
        print(f"完了しなかった試行: {[t['target_dir'] for t in unfinished]}", flush=True)
    else:
        print("全ての学習が終了しました．", flush=True)


if __name__ == "__main__":
    main()
