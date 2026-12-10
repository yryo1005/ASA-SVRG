"""
論文の表V〜XI の値を `results/` のログから計算し，Markdown で保存するスクリプト．

標準誤差は標本標準偏差（`ddof=1`）を $ \\sqrt{5} $ で割った値）．

| 表 | 内容 | 結果 |
|---|---|---|
| 表V | Mushroom，random reshuffling の経験的な縮小率 $ \\hat{r} $［$ \\times 10^{-2} $］（10構成 × 7つの $ \\rho $） | `results/mushroom` |
| 表VI | Mushroom，random reshuffling で目的関数誤差が $ 10^{-12} $ 以下になる $ \\#\\mathrm{grad}/N $ | 同上 |
| 表VII | Mushroom，独立一様サンプリングの誤差床［$ \\times 10^{-4} $］（最後の20外側ループの算術平均） | 同上 |
| 表VIII | CIFAR-10（ミニバッチ128）の各構成の学習損失，テスト精度，近似誤差 | `results/cifar10/bs128_*` |
| 表IX | 各ミニバッチサイズの最終のテスト精度［%］ | `results/cifar10/*`，`results/imagewoof/*` |
| 表X | 予算の後半のテスト精度の変動［ポイント］ | 同上 |
| 表XI | 1エポックの計算時間［s］ | `results/{cifar10,imagewoof}/*/epoch_time`，`results/imagewoof/bs128_*` |

使い方（リポジトリのルートで）:
    python paper/make_tables.py [--output paper/tables/tables.md]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)
import fig_batch_sizes  # noqa: E402
import fig_cifar10_bs128  # noqa: E402
import mushroom_configs as mc  # noqa: E402
import nonconvex_results  # noqa: E402

# 表V〜VII の行：(手法名, inner_start, Method, Snapshot, Inner start)
MUSHROOM_ROWS = [("SVRG_random", "snapshot", "SVRG", "random", "reset"),
                 ("SVRG_random", "last_iterate", "SVRG", "random", "continue"),
                 ("SVRG", "snapshot", "SVRG", "final", "reset (= continue)"),
                 ("SVRG_average", "snapshot", "SVRG", "average", "reset"),
                 ("SVRG_average", "last_iterate", "SVRG", "average", "continue"),
                 ("NFG_SVRG_random", "snapshot", "NFG-SVRG", "random", "reset"),
                 ("NFG_SVRG_random", "last_iterate", "NFG-SVRG", "random", "continue"),
                 ("NFG_SVRG", "snapshot", "NFG-SVRG", "final", "reset (= continue)"),
                 ("ASA_SVRG", "snapshot", "ASA-SVRG", "average", "reset"),
                 ("ASA_SVRG", "last_iterate", "ASA-SVRG", "average", "continue")]
# 表IX〜XI の列（fig_batch_sizes の手法のキー）
NONCONVEX_COLUMNS = [("SGD", "SGD"), ("SVRG", "SVRG"), ("NFG_SVRG", "NFG-SVRG"),
                     ("ASA_SVRG_reset", "ASA-SVRG (reset)"), ("ASA_SVRG", "ASA-SVRG (continue)")]
# 表XI：(手法のディレクトリ名, 列名)．ASA-SVRG は continue
TIME_METHODS = [("SGD", "SGD"), ("SVRG_final", "SVRG"), ("NFG-SVRG_final", "NFG-SVRG"), ("ASA-SVRG_continue", "ASA-SVRG")]
TIME_REPEATS = 3
# 表XI の ImageWoof・ミニバッチ128 の行は図3 と同じ実行（results/imagewoof/bs128_lr0.001_lambda0.0005）から求める
IMAGE_CONDITION = "bs{}_lr0.001_lambda0.0005"


def five_runs(runs: list, method: str, inner_start, sampling: str, rho: float) -> list:
    """
    概要: 1つの構成・サンプリング方式・$ \\rho $ の5シードの試行を返す．
    引数: runs (list of dict)．method (str)．inner_start (str または None)．sampling (str)．rho (float)．
    戻り値: selected (list of dict)．
    """
    selected = mc.select(runs, method, inner_start, sampling, rho)
    assert len(selected) == 5, (method, inner_start, sampling, rho, len(selected))
    return selected


def table_v(runs: list) -> list:
    """
    概要: 表V（$ \\hat{r} $［$ \\times 10^{-2} $］，random reshuffling）を作る．セルは `mushroom_configs.hat_r_cell`．
        学習率はシードごとに異なる（定数をシードの学習データから求める）ため，5シードの平均を示す（論文の mean η）．
    引数: runs (list of dict)．
    戻り値: lines (list of str)．
    """
    rhos = mc.RHO_CONDITIONS
    etas = [mc.mean_se([r["config"]["eta"] for r in five_runs(runs, "SVRG_random", "snapshot", "random_reshuffle", rho)])[0]
            for rho in rhos]
    lines = ["## Table V: Empirical contraction factor r̂ [×10⁻²] on Mushroom (random reshuffling)", "",
             "| Method | Snapshot | Inner start | " + " | ".join(f"ρ = {r:g}" for r in rhos) + " |",
             "|---|---|---|" + "---:|" * len(rhos),
             "| | | mean η [×10⁻³] | " + " | ".join(f"{e / 1e-3:.2f}" for e in etas) + " |"]
    for method, start, name, snapshot, start_name in MUSHROOM_ROWS:
        cells = [mc.hat_r_cell(five_runs(runs, method, start, "random_reshuffle", rho)) for rho in rhos]
        lines.append(f"| {name} | {snapshot} | {start_name} | " + " | ".join(cells) + " |")
    lines += ["", "¶: Δ_s falls below 10⁻¹² at s = 3, so r̂ is computed from the two points as Δ₂/Δ₁.", ""]
    return lines


def table_vi(runs: list) -> list:
    """
    概要: 表VI（random reshuffling で目的関数誤差が $ 10^{-12} $ 以下になる $ \\#\\mathrm{grad}/N $）を作る．
        セルは `mushroom_configs.reach_cell`．
    引数: runs (list of dict)．
    戻り値: lines (list of str)．
    """
    rhos = mc.RHO_CONDITIONS
    lines = ["## Table VI: #grad/N required to reach an objective error of 10⁻¹² on Mushroom (random reshuffling)", "",
             "| Method | Snapshot | Inner start | " + " | ".join(f"ρ = {r:g}" for r in rhos) + " |",
             "|---|---|---|" + "---:|" * len(rhos)]
    for method, start, name, snapshot, start_name in MUSHROOM_ROWS:
        cells = [mc.reach_cell(five_runs(runs, method, start, "random_reshuffle", rho)) for rho in rhos]
        lines.append(f"| {name} | {snapshot} | {start_name} | " + " | ".join(cells) + " |")
    return lines + [""]


def table_vii(runs: list) -> list:
    """
    概要: 表VII（独立一様サンプリングの観測された誤差床［$ \\times 10^{-4} $］）を作る．誤差床は試行ごとの最後の20外側ループの
        算術平均（`mushroom_configs.tail_stat`）である．行は SGD と平均勾配を使う5構成（`mushroom_configs.FLOOR_CONFIGS`）．
        全勾配の SVRG は近似誤差が恒等的に0で，目的関数誤差も丸め誤差の水準まで下がるため，論文と同じく表に含めない．
    引数: runs (list of dict)．
    戻り値: lines (list of str)．
    """
    rhos = mc.UNIFORM_RHOS
    names = {(m, s): (name, snapshot, start_name) for m, s, name, snapshot, start_name in MUSHROOM_ROWS}
    names[mc.SGD_CONFIG] = ("SGD", "—", "—")
    head = " | ".join(f"Obj. (ρ = {r:g}) | Approx. (ρ = {r:g})" for r in rhos)
    lines = ["## Table VII: Observed error floors [×10⁻⁴] on Mushroom (independent uniform sampling)", "",
             f"| Method | Snapshot | Inner start | {head} |", "|---|---|---|" + "---:|" * (2 * len(rhos))]
    for method, start in mc.FLOOR_CONFIGS:
        cells = []
        for rho in rhos:
            selected = five_runs(runs, method, start, "uniform_with_replacement", rho)
            if method == "SGD":
                cells += [mc.fmt_mse([mc.tail_stat(r, "objective_gap") for r in selected], 1e-4, 1), "—"]
            else:
                cells += [mc.fmt_mse([mc.tail_stat(r, key) for r in selected], 1e-4)
                          for key in ("objective_gap", "approx_error")]
        name, snapshot, start_name = names[(method, start)]
        lines.append(f"| {name} | {snapshot} | {start_name} | " + " | ".join(cells) + " |")
    return lines + ["", "SVRG is omitted: its approximation error is identically zero and its objective error decreases to "
                        "the level of rounding error in all five configurations.", ""]


def table_viii() -> list:
    """
    概要: 表VIII（CIFAR-10，ミニバッチ128 の各構成の予算での学習損失・テスト精度と，予算の後半の近似誤差の中央値）を作る．
    引数: なし．
    戻り値: lines (list of str)．
    """
    src = fig_cifar10_bs128.sources(_REPO_ROOT)
    lines = ["## Table VIII: Results of each configuration on CIFAR-10 (mini-batch size 128)", "",
             "| Method | Snapshot | Inner start | Training loss | Test accuracy [%] | Approximation error |",
             "|---|---|---|---:|---:|---:|"]
    for name, snapshot, start, _, _ in fig_cifar10_bs128.TABLE_ROWS:
        cond, kind = src[name]
        v = fig_cifar10_bs128.row_values(fig_cifar10_bs128.load(cond, kind), kind)
        assert v["n_seeds"] == 5, name
        if v["err"]:
            exp = int(np.floor(np.log10(v["err"][0])))
            err = f"({v['err'][0] / 10 ** exp:.2f} ± {v['err'][1] / 10 ** exp:.2f}) × 10^{exp}"
        else:
            err = "0" if kind == "full" else "—"
        lines.append(f"| {fig_cifar10_bs128.method_name(name)} | {snapshot} | {start} | "
                     f"{v['loss'][0]:.3f} ± {v['loss'][1]:.3f} | {v['acc'][0]:.1f} ± {v['acc'][1]:.1f} | {err} |")
    return lines + [""]


def nonconvex_mark(row: dict) -> str:
    """
    概要: 打ち切られた試行がある設定に付ける記号（論文の表IX・X と同じ）を返す．
    引数: row (dict)．`fig_batch_sizes.aggregate` の1行．
    戻り値: mark (str)．
    """
    marks = {("CIFAR-10", 32, "ASA_SVRG"): "†", ("CIFAR-10", 32, "NFG_SVRG"): "‡",
             ("CIFAR-10", 32, "ASA_SVRG_reset"): "§"}
    return marks.get((row["dataset"], row["bs"], row["method"]), "")


def tables_ix_x() -> list:
    """
    概要: 表IX（予算での最終のテスト精度）と表X（予算の後半のテスト精度の変動）を作る．
    引数: なし．
    戻り値: lines (list of str)．
    """
    rows = fig_batch_sizes.aggregate(_REPO_ROOT)
    head = " | ".join(label for _, label in NONCONVEX_COLUMNS)
    ix = ["## Table IX: Final test accuracy [%] for each mini-batch size", "",
          f"| Dataset | Mini-batch size | Budget #grad/N | {head} |", "|---|---:|---:|" + "---:|" * len(NONCONVEX_COLUMNS)]
    x = ["## Table X: Fluctuation of the test accuracy in the second half of the budget [percentage points]", "",
         f"| Dataset | Mini-batch size | {head} |", "|---|---:|" + "---:|" * len(NONCONVEX_COLUMNS)]
    for setting in nonconvex_results.NONCONVEX_SETTINGS:
        dataset, _, _, bs, _, _, budget = setting
        acc_cells, change_cells = [], []
        for key, _ in NONCONVEX_COLUMNS:
            row = fig_batch_sizes.find(rows, dataset, bs, key)
            assert row["n"] == 5, (dataset, bs, key, row["n"])
            mark = nonconvex_mark(row)
            acc_cells.append(f"{row['acc'][0]:.1f} ± {row['acc'][1]:.1f}{mark}")
            near_chance = mark != ""  # 精度が乱択の水準にある設定は変動を示さない（論文と同じ）
            change_cells.append(f"—{mark}" if near_chance or row["change"] is None
                                else f"{row['change'][0]:.2f} ± {row['change'][1]:.2f}")
        ix.append(f"| {dataset} | {bs} | {budget:g} | " + " | ".join(acc_cells) + " |")
        x.append(f"| {dataset} | {bs} | " + " | ".join(change_cells) + " |")
    notes = ["", "†: ASA-SVRG (continue), three trials terminated; ‡: NFG-SVRG, training collapsed in all five trials; "
             "§: ASA-SVRG (reset), two trials terminated (see Section 4.4 of the paper).", ""]
    return ix + notes + x + [""]


def epoch_time_of(log_path: str) -> float:
    """
    概要: 1回の計測の1エポックの時間（2〜4エポック目の平均．1エポック目は準備運転として除く）を求める．
    引数: log_path (str)．`log.json` のパス．
    戻り値: seconds (float)．
    """
    with open(log_path) as f:
        log = json.load(f)
    total = np.asarray(log["time_optimizer"]) + np.asarray(log["time_svrg_full_grad"])
    epochs = list(log["epoch"])
    return float((total[epochs.index(4)] - total[epochs.index(1)]) / 3)


def walltime_epoch_times() -> dict:
    """
    概要: ImageWoof・ミニバッチ128 の1エポックの時間（図3 と同じ実行．シードごとの `elapsed_time` の
        2エポック目以降の増分の中央値の，5シードの平均）を求める．
    引数: なし．
    戻り値: times (dict)．{列名: 秒}．
    """
    root = os.path.join(_REPO_ROOT, "results", "imagewoof", IMAGE_CONDITION.format(128))
    times = {}
    for label, column in TIME_METHODS:
        per_seed = []
        for path in sorted(glob.glob(os.path.join(root, label, "*", "log.json"))):
            with open(path) as f:
                elapsed = np.asarray(json.load(f)["elapsed_time"], dtype=np.float64)
            per_seed.append(float(np.median(np.diff(elapsed[1:]))))
        assert len(per_seed) == 5, column
        times[column] = float(np.mean(per_seed))
    return times


def table_xi() -> list:
    """
    概要: 表XI（1エポックの計算時間［s］）を作る．ImageWoof・ミニバッチ128 以外は3回の計測の平均である．
    引数: なし．
    戻り値: lines (list of str)．
    """
    walltime = walltime_epoch_times()
    lines = ["## Table XI: Computation time per epoch [s]", "",
             "| Dataset | Mini-batch size | " + " | ".join(label for _, label in TIME_METHODS) + " |",
             "|---|---:|" + "---:|" * len(TIME_METHODS)]
    for dataset, label in (("cifar10", "CIFAR-10"), ("imagewoof", "ImageWoof")):
        for bs in (32, 128, 512):
            if (dataset, bs) == ("imagewoof", 128):
                cells = [f"{walltime[column]:.2f}" for _, column in TIME_METHODS]
            else:
                root = os.path.join(_REPO_ROOT, "results", dataset, IMAGE_CONDITION.format(bs), "epoch_time")
                cells = [f"{np.mean([epoch_time_of(os.path.join(root, m, f'rep{r}', 'log.json')) for r in range(TIME_REPEATS)]):.2f}"
                         for m, _ in TIME_METHODS]
            lines.append(f"| {label} | {bs} | " + " | ".join(cells) + " |")
    return lines + [""]


def main() -> None:
    """
    概要: コマンドライン引数を読み，表V〜XI を Markdown で保存する．
    引数: なし．
    戻り値: なし．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=os.path.join(_THIS_DIR, "tables", "tables.md"))
    args = parser.parse_args()
    runs = mc.load_runs(os.path.join(_REPO_ROOT, "results", "mushroom"))
    lines = ["# Tables V–XI of the paper", "",
             "Generated by `python paper/make_tables.py` from the logs in `results/`. "
             "Each cell is the mean ± standard error over five seeds.", ""]
    lines += table_v(runs) + table_vi(runs) + table_vii(runs) + table_viii() + tables_ix_x() + table_xi()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
