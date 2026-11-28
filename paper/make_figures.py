"""
論文の9つの図（図1〜3，図B-1〜B-6）を `results/` のログから描くスクリプト．

論文と同じ寸法と字の大きさ（`paper_figure_style.use_paper()`）で描き，PDF と PNG を保存する．各図の関数は次のモジュールにある．

| 図 | ファイル名 | モジュール |
|---|---|---|
| 図1（Mushroom，$ \\rho = 298.4 $） | `fig1_mushroom_rho298p4` | `fig_mushroom.make_final_figure` |
| 図2（CIFAR-10，ミニバッチ128） | `fig2_cifar10_bs128` | `fig_cifar10_bs128.make_figure` |
| 図3（ImageWoof，ミニバッチ128，実時間） | `fig3_imagewoof_bs128_walltime` | `fig_imagewoof_walltime.make_walltime_figure` |
| 図B-1（a9a，MSE） | `figB1_a9a_mse` | `fig_a9a.make_figure` |
| 図B-2（a9a，BCE） | `figB2_a9a_bce` | `fig_a9a.make_figure` |
| 図B-3（CIFAR-10，ミニバッチ512） | `figB3_cifar10_bs512` | `fig_batch_sizes.make_figure` |
| 図B-4（CIFAR-10，ミニバッチ32） | `figB4_cifar10_bs32` | `fig_batch_sizes.make_figure` |
| 図B-5（ImageWoof，ミニバッチ512） | `figB5_imagewoof_bs512` | `fig_batch_sizes.make_figure` |
| 図B-6（ImageWoof，ミニバッチ32） | `figB6_imagewoof_bs32` | `fig_batch_sizes.make_figure` |

使い方（リポジトリのルートで）:
    python paper/make_figures.py [--output-dir paper/figures]
"""

import argparse
import os
import shutil
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, _THIS_DIR)
import paper_figure_style as fs  # noqa: E402

fs.use_paper()

import fig_a9a  # noqa: E402
import fig_batch_sizes  # noqa: E402
import fig_cifar10_bs128  # noqa: E402
import fig_imagewoof_walltime  # noqa: E402
import fig_mushroom  # noqa: E402
import mushroom_assets  # noqa: E402
import nonconvex_results  # noqa: E402

# (各モジュールが保存するファイル名, 論文の図の番号に合わせたファイル名)
FIGURES = [
    ("e1_final_rho298.4_xmax31", "fig1_mushroom_rho298p4"),
    ("e2_cifar10_bs128", "fig2_cifar10_bs128"),
    ("e3_imagewoof_bs128_walltime", "fig3_imagewoof_bs128_walltime"),
    ("e8_a9a_mse_xmax31", "figB1_a9a_mse"),
    ("e8_a9a_bce_xmax31", "figB2_a9a_bce"),
    ("e2_cifar10_bs512", "figB3_cifar10_bs512"),
    ("e2_cifar10_bs32", "figB4_cifar10_bs32"),
    ("e3_imagewoof_bs512", "figB5_imagewoof_bs512"),
    ("e3_imagewoof_bs32", "figB6_imagewoof_bs32"),
]


def draw_all(repo: str, work_dir: str) -> None:
    """
    概要: 9つの図を各モジュールの関数で描き，作業用のディレクトリに保存する．
    引数: repo (str)．リポジトリのルート．work_dir (str)．作業用のディレクトリ．
    戻り値: なし．
    """
    results = os.path.join(repo, "results")
    os.makedirs(work_dir, exist_ok=True)
    runs = mushroom_assets.load_runs(os.path.join(results, "mushroom"))
    fig_mushroom.make_final_figure(runs, 298.4, 31.0, work_dir)
    fig_cifar10_bs128.make_figure(fig_cifar10_bs128.sources(repo), work_dir)
    fig_imagewoof_walltime.make_walltime_figure(os.path.join(results, "imagewoof", "bs128_lr0.001_lambda0.0005"), work_dir,
                                                "e3_imagewoof_bs128_walltime")
    for loss in ("mse", "bce"):
        fig_a9a.make_figure(results, loss, work_dir)
    keys = ["ASA_SVRG", "ASA_SVRG_reset", "NFG_SVRG", "SVRG", "SGD"]
    for setting in nonconvex_results.NONCONVEX_SETTINGS:
        dataset, batch_size = setting[0], setting[3]
        if batch_size == 128:
            continue
        prefix = "e2_cifar10" if dataset == "CIFAR-10" else "e3_imagewoof"
        fig_batch_sizes.make_figure(repo, setting, work_dir, keys, f"{prefix}_bs{batch_size}")


def collect(work_dir: str, output_dir: str) -> None:
    """
    概要: 作業用のディレクトリの図を，論文の図の番号に合わせたファイル名で保存先にコピーする．
    引数: work_dir (str)．output_dir (str)．
    戻り値: なし．
    """
    os.makedirs(output_dir, exist_ok=True)
    for name, target in FIGURES:
        for ext in (".pdf", ".png"):
            shutil.copy(os.path.join(work_dir, name + ext), os.path.join(output_dir, target + ext))
        print(f"{target}.pdf / .png")


def main() -> None:
    """
    概要: コマンドライン引数を読み，全ての図を描いて保存する．
    引数: なし．
    戻り値: なし．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=os.path.join(_THIS_DIR, "figures"))
    args = parser.parse_args()
    work_dir = os.path.join(args.output_dir, "_work")
    draw_all(_REPO_ROOT, work_dir)
    collect(work_dir, args.output_dir)
    shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
