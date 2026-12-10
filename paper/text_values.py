r"""
論文の本文と査読への回答書に書いた数値のうち，表V〜XI と図に無いものを `results/` のログから計算し，Markdown で保存するスクリプト．

各行は，論文の節，数値の内容，論文（または回答書）に書いた値，ログから計算した値である．論文の値は丸めた値であり，
「論文の値」の列は比較のために書き写したものである（計算には使わない）．

計算の定義は，論文の作業時にその数値を求めた集計と同じである（各関数の docstring に出どころを書いた）．

| 節 | 内容 | 関数 | 論文の作業時の集計 |
|---|---|---|---|
| 4.1節（Mushroom） | シードごとの定数，$ r_{c} $ と $ \hat{r} $，到達，テストの正解数の一致，最後の精度，誤差床の範囲，表VII の reset と continue の差 | `mushroom_values` | E13 の集計（`analysis_e13.py` の `text_numbers`，`derived_numbers`，`rc_check_table`，`accuracy_coincidence`），reset と continue の確認 |
| 4.2節（CIFAR-10，ミニバッチ128） | 全勾配を平均勾配に置き換えたときの精度の変化，学習が崩れた NFG-SVRG の勾配のノルム，表VIII の近似誤差の seed ごとの値 | `cifar10_bs128_values` | 表VIII の集計（`make_report091_e2.py`），E13 の集計（`collapse_rows`，`table_viii_source`） |
| 4.3節（ImageWoof，実時間） | 1エポックの時間，予算までの実時間，300 s・600 s での精度，40% に達する時刻，最初の全勾配の時間，5周の時間の差 | `walltime_values` | 図3 の集計（`make_report114.py`，`analysis_ex016.py`） |
| 4.4節 | 表IX・X から導く差と範囲，SGD の評価間隔2の揺らぎ，1勾配あたりの時間，繰り返しの計測の差，ミニバッチ32 の発散 | `batch_size_values` | 表IX・X の集計（`make_report100_e6_e7.py`），E13 の集計（`sgd_fluctuation_table`），表XI の集計（`make_report095_time_table.py`） |
| 付録B.1〜B.3 | a9a（MSE）の勾配のノルムと精度，停止と停滞，ミニバッチ32 の精度の山と近似誤差，勾配のノルムの比 | `appendix_values` | 付録の図の集計（`make_report098_e8.py`，`make_report100_e6_e7.py`）と論文の作業時の確認 |

使い方（リポジトリのルートで）:
    python paper/text_values.py [--output paper/tables/text_values.md]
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
from grad_count import grad_per_n  # noqa: E402

RESULTS = os.path.join(_REPO_ROOT, "results")
IMAGE_CONDITION = "bs{}_lr0.001_lambda0.0005"
# 4.3節：図3 の5系列（results/imagewoof/bs128_lr0.001_lambda0.0005 の下のディレクトリ名, 表示名）
WALLTIME_SERIES = [("SGD", "SGD"), ("SVRG_final", "SVRG"), ("NFG-SVRG_final", "NFG-SVRG"),
                   ("ASA-SVRG_continue", "ASA-SVRG (continue)"), ("ASA-SVRG_reset", "ASA-SVRG (reset)")]
# 表XI：(手法のディレクトリ名, 列名, 1エポックの勾配の計算回数 / N)
TIME_METHODS = [("SGD", "SGD", 1), ("SVRG_final", "SVRG", 3), ("NFG-SVRG_final", "NFG-SVRG", 2),
                ("ASA-SVRG_continue", "ASA-SVRG", 2)]
TIME_REPEATS = 3


def row(section: str, quantity: str, paper: str, computed: str) -> dict:
    """
    概要: 出力の1行を作る．
    引数: section (str)．quantity (str)．paper (str)．論文の値．computed (str)．ログから計算した値．
    戻り値: row (dict)．
    """
    return {"section": section, "quantity": quantity, "paper": paper, "computed": computed}


def span(values, fmt: str = "{:.2f}") -> str:
    """
    概要: 値の列の最小と最大を「最小–最大」の文字列にする．
    引数: values (iterable of float)．fmt (str)．書式．
    戻り値: text (str)．
    """
    arr = np.asarray(list(values), dtype=np.float64)
    low, high = fmt.format(arr.min()), fmt.format(arr.max())
    return low if low == high else f"{low}–{high}"


def load_json(path: str) -> dict:
    """
    概要: JSON ファイルを読み込む．
    引数: path (str)．
    戻り値: data (dict)．
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 4.1節（Mushroom）
# 計算の定義は，論文の数値を求めた E13 の集計（`analysis_e13.py` の `text_numbers`，`derived_numbers`，`rc_check_table`，
# `accuracy_coincidence`，`final_accuracies`）と同じである．$ r_{c} $，到達，床は `mushroom_configs` の関数で求める．

# 3つの Algorithm の構成（random・reset の SVRG と NFG-SVRG，reset の ASA-SVRG）
ALGORITHM_CONFIGS = {"SVRG": ("SVRG_random", "snapshot"), "NFG-SVRG": ("NFG_SVRG_random", "snapshot"),
                     "ASA-SVRG": ("ASA_SVRG", "snapshot")}
# 全勾配から平均勾配への置き換えの組：(全勾配の構成, 平均勾配の構成)
AVERAGE_PAIRS = [(("SVRG_average", s), ("ASA_SVRG", s)) for s in ("snapshot", "last_iterate")]
RANDOM_FINAL_PAIRS = [(("SVRG_random", "snapshot"), ("NFG_SVRG_random", "snapshot")),
                      (("SVRG_random", "last_iterate"), ("NFG_SVRG_random", "last_iterate")),
                      (("SVRG", "snapshot"), ("NFG_SVRG", "snapshot"))]
SVRG_CONFIGS = [("SVRG_random", "snapshot"), ("SVRG_random", "last_iterate"), ("SVRG", "snapshot"),
                ("SVRG_average", "snapshot"), ("SVRG_average", "last_iterate")]
NFG_CONFIGS = [("NFG_SVRG_random", "snapshot"), ("NFG_SVRG_random", "last_iterate"), ("NFG_SVRG", "snapshot")]
ASA_CONFIGS = [("ASA_SVRG", "snapshot"), ("ASA_SVRG", "last_iterate")]


def mushroom_constants(runs: list) -> list:
    """
    概要: シードごとの定数 $ L $，$ \\lambda = \\mu $ と，$ \\rho = 298.4 $ の学習率の範囲（4.1節）．値は各試行の `config.json` にある．
    引数: runs (list of dict)．
    戻り値: rows (list of dict)．
    """
    configs = [r["config"] for r in mc.select(runs, "ASA_SVRG", "snapshot", "random_reshuffle", 298.4)]
    return [row("4.1", "L over the seeds", "31.44–32.89", span([c["L"] for c in configs])),
            row("4.1", "λ = μ over the seeds", "0.916–0.958", span([c["reg_lambda"] for c in configs], "{:.3f}")),
            row("4.1", "η = 0.99/(3L) for ρ = 298.4 [×10⁻²]", "1.003–1.050",
                span([c["eta"] / 1e-2 for c in configs], "{:.3f}"))]


def mushroom_rates(runs: list) -> list:
    """
    概要: random reshuffling の $ r_{c} $ と $ \\hat{r} $ に関する4.1節と回答書 A-2 の数値（`derived_numbers`，`rc_check_table`）．
    引数: runs (list of dict)．
    戻り値: rows (list of dict)．
    """
    def hr(config, rho, sampling="random_reshuffle"):
        return mc.mean_se([mc.hat_r_seed(r) for r in mc.select(runs, *config, sampling, rho)])

    def reach(config, rho):
        return mc.mean_se([mc.reach_grad_n(r) for r in mc.select(runs, *config, "random_reshuffle", rho)])[0]

    configs = [(m, s) for _, m, s, _ in mc.CONFIGS]
    trials = [(mc.hat_r_seed(r), rho) for c in configs for rho in mc.RHO_CONDITIONS
              for r in mc.select(runs, *c, "random_reshuffle", rho)]
    trials = [(v, rho) for v, rho in trials if v is not None]
    means = [(hr(c, rho)[0], rho) for c in configs for rho in mc.RHO_CONDITIONS]
    n_reached = sum(mc.reach_grad_n(r) is not None for c in configs for rho in mc.RHO_CONDITIONS
                    for r in mc.select(runs, *c, "random_reshuffle", rho))
    pilcrow = mc.select(runs, "SVRG_average", "snapshot", "random_reshuffle", 298.4)
    alg = {name: {rho: hr(c, rho)[0] / 1e-2 for rho in mc.RHO_CONDITIONS} for name, c in ALGORITHM_CONFIGS.items()}
    best = [f"{rho:g}: {min(alg, key=lambda n: alg[n][rho])}" for rho in mc.RHO_CONDITIONS]
    svrg_best = []
    for rho in mc.RHO_CONDITIONS:
        c = min(SVRG_CONFIGS, key=lambda c: hr(c, rho)[0])
        if c[0] == "SVRG_average":
            svrg_best.append(f"{rho:g} ({mc.CONFIGS[[x[1:3] for x in mc.CONFIGS].index(c)][0].split(' / ')[2]})")
    rows = [row("4.1", "¶ SVRG (average, reset), ρ = 298.4: r̂ [×10⁻⁴]; s_end of the seeds", "1.42; 2",
                f"{hr(('SVRG_average', 'snapshot'), 298.4)[0] / 1e-4:.2f}; "
                + ", ".join(str(v) for v in sorted({mc.s_end_of(r) for r in pilcrow}))),
            row("4.1", "trials that reach 10⁻¹² under random reshuffling", "all 350", f"{n_reached} of {len(trials)}"),
            row("4.1", "#grad/N to reach 10⁻¹² at ρ = 298.4: ASA-SVRG, SVRG, NFG-SVRG", "11.6, 19.2, 25.2",
                ", ".join(f"{reach(ALGORITHM_CONFIGS[n], 298.4):.1f}" for n in ("ASA-SVRG", "SVRG", "NFG-SVRG"))),
            row("4.1", "trials with r_c < ρ", "all 350", f"{sum(v < rho for v, rho in trials)} of {len(trials)}"),
            row("4.1", "max r_c; max r_c/ρ", "0.30; 0.59",
                f"{max(v for v, _ in trials):.2f}; {max(v / rho for v, rho in trials):.2f}"),
            row("4.1", "max r̂ (Table V); max r̂/ρ", "0.18; 0.36",
                f"{max(v for v, _ in means):.2f}; {max(v / rho for v, rho in means):.2f}"),
            row("A-2", "max r_c for ρ ≥ 1", "0.14", f"{max(v for v, rho in trials if rho >= 1):.2f}")]
    for rho, paper in ((1.0, "(0.29 ± 0.20) × 10⁻²"), (298.4, "(0.87 ± 0.12) × 10⁻²")):
        m, se, _ = hr(("SVRG_random", "snapshot"), rho, "uniform_with_replacement")
        rows.append(row("4.1", f"SVRG (random, reset), uniform sampling, ρ = {rho:g}: r̂", paper,
                        f"({m / 1e-2:.2f} ± {se / 1e-2:.2f}) × 10⁻²"))
    asa, svrg, nfg = alg["ASA-SVRG"], alg["SVRG"], alg["NFG-SVRG"]
    rows += [row("4.1", "r̂ of ASA-SVRG (reset): ρ = 0.5; ρ ≥ 2 [×10⁻²]", "1.38; 0.14–0.18",
                 f"{asa[0.5]:.2f}; {span([asa[r] for r in (2.0, 10.0, 298.4)])}"),
             row("4.1", "r̂ of SVRG (random, reset): ρ ≤ 1; ρ = 298.4 [×10⁻²]", "0.21–0.32; 1.23",
                 f"{span([svrg[r] for r in (0.5, 0.64, 0.8, 1.0)])}; {svrg[298.4]:.2f}"),
             row("4.1", "r̂ of NFG-SVRG (random, reset) [×10⁻²]", "6.0–15.4", span(nfg.values(), "{:.1f}")),
             row("4.1", "smallest r̂ of the three algorithms for each ρ", "SVRG for ρ < 1, ASA-SVRG for ρ ≥ 1", "; ".join(best)),
             row("4.1", "ρ = 0.8: r̂ of SVRG vs ASA-SVRG [×10⁻²]; #grad/N to reach 10⁻¹²", "0.26 vs 0.42; 12.6 vs 12.0",
                 f"{svrg[0.8]:.2f} vs {asa[0.8]:.2f}; {reach(ALGORITHM_CONFIGS['SVRG'], 0.8):.1f} vs "
                 f"{reach(ALGORITHM_CONFIGS['ASA-SVRG'], 0.8):.1f}"),
             row("4.1", "max r̂ of the two ASA-SVRG configurations; min r̂ of the three NFG-SVRG configurations [×10⁻²]",
                 "1.38; 5.68", f"{max(hr(c, rho)[0] for c in ASA_CONFIGS for rho in mc.RHO_CONDITIONS) / 1e-2:.2f}; "
                 f"{min(hr(c, rho)[0] for c in NFG_CONFIGS for rho in mc.RHO_CONDITIONS) / 1e-2:.2f}"),
             row("4.1", "#grad/N to reach 10⁻¹²: ASA-SVRG (two configurations); NFG-SVRG (three)", "11.2–16.0; 20.0–30.4",
                 f"{span([reach(c, rho) for c in ASA_CONFIGS for rho in mc.RHO_CONDITIONS], '{:.1f}')}; "
                 f"{span([reach(c, rho) for c in NFG_CONFIGS for rho in mc.RHO_CONDITIONS], '{:.1f}')}"),
             row("4.1", "ρ for which the average snapshot gives the smallest r̂ among the five SVRG configurations",
                 "ρ ≥ 0.64 (continue for ρ ≤ 1, reset for ρ ≥ 2)", ", ".join(svrg_best)),
             row("4.1", "ρ = 0.5: r̂ of SVRG (average, reset), (average, continue), (final) [×10⁻²]", "1.44, 0.16, 0.09",
                 ", ".join(f"{hr(c, 0.5)[0] / 1e-2:.2f}" for c in
                           (("SVRG_average", "snapshot"), ("SVRG_average", "last_iterate"), ("SVRG", "snapshot"))))]
    d_avg = [reach(b, rho) - reach(a, rho) for a, b in AVERAGE_PAIRS for rho in mc.RHO_CONDITIONS]
    d_rf = [reach(b, rho) - reach(a, rho) for a, b in RANDOM_FINAL_PAIRS for rho in mc.RHO_CONDITIONS]
    d_298 = [reach(b, 298.4) - reach(a, 298.4) for a, b in RANDOM_FINAL_PAIRS]
    rows += [row("4.1", "change in #grad/N to reach 10⁻¹² by the average gradient, average snapshot (all ρ, both starts)",
                 "−5.0 to +2.6", span(d_avg, "{:+.1f}")),
             row("4.1", "ρ = 298.4: SVRG (average) and ASA-SVRG, reset; continue", "9.0 and 11.6; 12.0 and 12.0",
                 "; ".join(" and ".join(f"{reach(c, 298.4):.1f}" for c in pair) for pair in AVERAGE_PAIRS)),
             row("4.1", "delay by the average gradient, random and final snapshots (all ρ); at ρ = 298.4", "4.4–17.8; 4.6–6.0",
                 f"{span(d_rf, '{:.1f}')}; {span(d_298, '{:.1f}')}"),
             row("4.1", "ρ = 298.4: SVRG (random, final); NFG-SVRG (random, final)", "18.6–19.2; 23.2–25.2",
                 f"{span([reach(a, 298.4) for a, _ in RANDOM_FINAL_PAIRS], '{:.1f}')}; "
                 f"{span([reach(b, 298.4) for _, b in RANDOM_FINAL_PAIRS], '{:.1f}')}")]
    return rows


def accuracy_coincidence(runs: list, sampling: str) -> tuple:
    """
    概要: 図1(B) の NFG-SVRG（random，reset）と ASA-SVRG（reset）について，$ \\rho = 298.4 $ の5シードの全ての評価点で
        テストの正解数を比べる（`analysis_e13.accuracy_coincidence` と同じ．正解数の差も返す）．
    引数: runs (list of dict)．sampling (str)．
    戻り値: (n_equal, n_points, diffs, x_diff) の組．diffs は一致しない点の正解数の差の絶対値，x_diff はその点の #grad/N．
    """
    nfg = {r["seed"]: r for r in mc.select(runs, "NFG_SVRG_random", "snapshot", sampling, 298.4)}
    n_equal, n_points, diffs, x_diff = 0, 0, [], []
    for asa in mc.select(runs, "ASA_SVRG", "snapshot", sampling, 298.4):
        a, b = asa["log"]["test_correct"], nfg[asa["seed"]]["log"]["test_correct"]
        n = min(len(a), len(b))
        n_equal += sum(a[i] == b[i] for i in range(n))
        n_points += n
        diffs += [abs(a[i] - b[i]) for i in range(n) if a[i] != b[i]]
        x_diff += [asa["x"][i] for i in range(n) if a[i] != b[i]]
    return n_equal, n_points, diffs, x_diff


def mushroom_accuracy(runs: list) -> list:
    """
    概要: 図1(B) の正解数の一致（4.1節，回答書 B-4）と，random reshuffling の最後の外側ループのテスト精度
        （10構成，$ \\rho = 298.4 $，5シードの平均．`analysis_e13.final_accuracies`）．
    引数: runs (list of dict)．
    戻り値: rows (list of dict)．
    """
    n_eq, n, diffs, x_diff = accuracy_coincidence(runs, "random_reshuffle")
    n_eq_u, n_u, _, _ = accuracy_coincidence(runs, "uniform_with_replacement")
    finals = sorted({f"{100 * np.mean([r['log']['accuracy'][-1] for r in mc.select(runs, m, s, 'random_reshuffle', 298.4)]):.2f}"
                     for _, m, s, _ in mc.CONFIGS})
    return [row("4.1, B-4", "NFG-SVRG vs ASA-SVRG (ρ = 298.4, random reshuffling): points with the same number of correct "
                "test samples", "492 of 505", f"{n_eq} of {n}"),
            row("4.1, B-4", "the other points: difference in correct samples; #grad/N", "1–7; 4–10",
                f"{span(diffs, '{:.0f}')}; {span(x_diff, '{:.0f}')}"),
            row("4.1, B-4", "same comparison under uniform sampling", "345 of 505", f"{n_eq_u} of {n_u}"),
            row("4.1", "test accuracy at the last outer loop (mean over the seeds), ten configurations, random reshuffling, "
                "ρ = 298.4 [%]", "88.66 for all", ", ".join(finals))]


def mushroom_floors(runs: list) -> list:
    """
    概要: 独立一様サンプリングの観測された誤差床（表VII と同じ最後の20外側ループの算術平均）から導く4.1節の数値
        （`analysis_e13.text_numbers` の床の範囲，SGD の床，SGD との比）と，構成の間の目的関数誤差の床の差．
        $ \\sigma^{2}/K $ との比は `mushroom_gradient_variance.py` で求める．
    引数: runs (list of dict)．
    戻り値: rows (list of dict)．
    """
    def floor(config, rho, key):
        return mc.mean_se([mc.tail_stat(r, key) for r in mc.select(runs, *config, "uniform_with_replacement", rho)])[0]

    avg = mc.FLOOR_CONFIGS[1:]
    obj = {rho: [floor(c, rho, "objective_gap") for c in avg] for rho in mc.UNIFORM_RHOS}
    sgd = [floor(mc.SGD_CONFIG, rho, "objective_gap") for rho in mc.UNIFORM_RHOS]
    low, high = min(min(v) for v in obj.values()), max(max(v) for v in obj.values())
    return [row("4.1", "objective-error floor of NFG-SVRG and ASA-SVRG (five configurations, three ρ) [×10⁻⁴]", "1.4–1.8",
                span([low / 1e-4, high / 1e-4], "{:.1f}")),
            row("4.1", "objective-error floor of SGD [×10⁻⁴]", "8.4–85.1", span(np.array(sgd) / 1e-4, "{:.1f}")),
            row("4.1", "SGD floor relative to those of NFG-SVRG and ASA-SVRG: min SGD / max others – max SGD / min others "
                "(for each ρ)³", "about 5 to 50 times", f"{min(sgd) / high:.1f}–{max(sgd) / low:.1f} "
                f"({min(g / max(obj[r]) for g, r in zip(sgd, mc.UNIFORM_RHOS)):.1f}–"
                f"{max(g / min(obj[r]) for g, r in zip(sgd, mc.UNIFORM_RHOS)):.1f})"),
            row("4.1", "difference of the objective-error floor among the five configurations, (max − min)/max for each ρ",
                "up to about 20%", ", ".join(f"{1 - min(v) / max(v):.1%} (ρ = {rho:g})" for rho, v in obj.items()))]


def mushroom_reset_continue(runs: list) -> list:
    """
    概要: 表VII の ASA-SVRG の reset と continue の比較（回答書 B-2.2）．
        - ρ = 0.5 の近似誤差の床（5シードの平均 ± 標準誤差，表示の桁を増やした値）．
        - 6組（目的関数誤差と近似誤差 × 3つの $ \\rho $）の床の平均の相対差 |reset − continue|/reset．
        - 同じシードの目的関数誤差の，外側ループごとの相対差 |reset − continue|/reset の最大（$ s \\ge 1 $．論文の作業時の
          確認と同じ定義）．
    引数: runs (list of dict)．
    戻り値: rows (list of dict)．
    """
    rel, per_loop, text_05 = [], [], ""
    for rho in mc.UNIFORM_RHOS:
        reset = mc.select(runs, "ASA_SVRG", "snapshot", "uniform_with_replacement", rho)
        cont = mc.select(runs, "ASA_SVRG", "last_iterate", "uniform_with_replacement", rho)
        for key in ("objective_gap", "approx_error"):
            (ma, sa, _), (mb, sb, _) = (mc.mean_se([mc.tail_stat(r, key) for r in rs]) for rs in (reset, cont))
            rel.append(abs(ma - mb) / ma)
            if rho == 0.5 and key == "approx_error":
                text_05 = f"({ma / 1e-4:.4f} ± {sa / 1e-4:.4f}) vs ({mb / 1e-4:.4f} ± {sb / 1e-4:.4f}) × 10⁻⁴"
        for r, c in zip(reset, cont):
            ga = np.asarray(r["log"]["objective_gap"][1:], dtype=np.float64)
            gb = np.asarray(c["log"]["objective_gap"][1:], dtype=np.float64)
            per_loop.append(float(np.max(np.abs(ga - gb) / ga)))
    return [row("B-2.2", "ASA-SVRG approximation-error floor, ρ = 0.5: reset vs continue",
                "(4.4280 ± 0.1769) vs (4.4279 ± 0.1770) × 10⁻⁴", text_05),
            row("B-2.2", "relative difference between the floors of reset and continue (six pairs)", "5 × 10⁻⁶ to 2 × 10⁻³",
                span(rel, "{:.0e}")),
            row("B-2.2", "max relative difference of the objective error of the same seed in an outer loop²",
                "up to about 30%", f"{max(per_loop):.0%}")]


def mushroom_values() -> list:
    """
    概要: 4.1節と回答書（A-2，B-2.2，B-4）の Mushroom の数値をまとめる．
    引数: なし．
    戻り値: rows (list of dict)．
    """
    runs = mc.load_runs(os.path.join(RESULTS, "mushroom"))
    return (mushroom_constants(runs) + mushroom_rates(runs) + mushroom_accuracy(runs) + mushroom_floors(runs)
            + mushroom_reset_continue(runs))


# ---------------------------------------------------------------- 4.2節（CIFAR-10，ミニバッチ128）

def cifar10_bs128_values() -> list:
    """
    概要: 表VIII の比較（全勾配を平均勾配に置き換えたときの精度の変化）と，学習が崩れた NFG-SVRG（random，continue）の
        $ \\|\\nabla f({\\mathbf z}_{s})\\| $ の SVRG（random，continue）との比，近似誤差の seed ごとの値（4.2節，回答書 A-3.4）．
    引数: なし．
    戻り値: rows (list of dict)．
    """
    src = fig_cifar10_bs128.sources(_REPO_ROOT)
    values = {name: fig_cifar10_bs128.row_values(fig_cifar10_bs128.load(*src[name]), src[name][1]) for name in src}
    drop_pairs = [("SVRG(random, reset)", "NFG-SVRG(random, reset)"), ("SVRG(random, continue)", "NFG-SVRG(random, continue)"),
                  ("SVRG(final)", "NFG-SVRG(final)")]
    # 本文の差は，表VIII の表示の桁（0.1）に丸めた値の差である
    shown = {name: round(v["acc"][0], 1) for name, v in values.items()}
    drops = [shown[a] - shown[b] for a, b in drop_pairs]
    se_full = [values[a]["acc"][1] for a, _ in drop_pairs]
    se_avg = [values[b]["acc"][1] for _, b in drop_pairs]
    gains = [shown[b] - shown[a] for a, b in
             [("SVRG(average, reset)", "ASA-SVRG(average, reset)"), ("SVRG(average, continue)", "ASA-SVRG(average, continue)")]]
    nfg = fig_cifar10_bs128.load(*src["NFG-SVRG(random, continue)"])
    svrg = fig_cifar10_bs128.load(*src["SVRG(random, continue)"])
    # 勾配のノルムは，同じ外側ループ（記録の最後の外側ループ s = 48）で比べる
    ratios, medians = [], []
    for a, b in zip(nfg, svrg):
        assert len(a["log"]["full_grad_norm_sq"]) == len(b["log"]["full_grad_norm_sq"])
        ratios.append(np.sqrt(a["log"]["full_grad_norm_sq"][-1] / b["log"]["full_grad_norm_sq"][-1]))
        mask = (a["x"] > fig_cifar10_bs128.BUDGET / 2) & (a["x"] <= fig_cifar10_bs128.BUDGET + 1e-9)
        medians.append(float(np.median(np.asarray(a["log"]["approx_error"])[mask])))
    collapsed = [r for r in ratios if r < 0.05]
    return [row("4.2, A-3.4", "accuracy drop by the average gradient, random and final snapshots [points]", "35.4–57.1",
                span(drops, "{:.1f}")),
            row("4.2, A-3.4", "standard error across seeds: full gradient → average gradient [points]",
                "0.3–0.9 → 3.7–4.5", f"{span(se_full, '{:.1f}')} → {span(se_avg, '{:.1f}')}"),
            row("4.2, A-3.4", "accuracy change by the average gradient, average snapshot (reset, continue) [points]",
                "+4.6, +1.5", ", ".join(f"{g:+.1f}" for g in gains)),
            row("4.2, A-3.4", "NFG-SVRG (random, continue): seeds whose ‖∇f(z_s)‖ is below 1/20 of "
                "SVRG (random, continue) in the same outer loop (s = 48)", "four of five", f"{len(collapsed)} of {len(ratios)}"),
            row("4.2, A-3.4", "ratio ‖∇f(z_s)‖ NFG-SVRG / SVRG (s = 48) in these seeds", "about 1/100–1/200",
                "1/" + span([1 / r for r in collapsed], "{:.0f}")),
            row("4.2", "NFG-SVRG (random, continue): per-seed median approximation error in the second half",
                "mean 2.88 × 10⁻³", ", ".join(f"{m:.2e}" for m in medians))]


# ---------------------------------------------------------------- 4.3節（ImageWoof，実時間）

def walltime_runs(label: str) -> list:
    """
    概要: 図3 の1系列の5シードのログを読み込む．
    引数: label (str)．手法のディレクトリ名．
    戻り値: runs (list of dict)．
    """
    paths = sorted(glob.glob(os.path.join(RESULTS, "imagewoof", IMAGE_CONDITION.format(128), label, "*", "log.json")))
    assert len(paths) == 5, (label, len(paths))
    return [load_json(p) for p in paths]


def walltime_curve(runs: list) -> tuple:
    """
    概要: 予算（$ \\#\\mathrm{grad}/N \\le 200 $）までの評価点の，実時間とテスト精度の5シードの平均（図3 の曲線）．
    引数: runs (list of dict)．
    戻り値: (t, acc) の組 (numpy.ndarray, numpy.ndarray)．acc は [%]．
    """
    length = min(len(r["test_accuracy"]) for r in runs)
    grad = grad_per_n(runs[0]["oracle_calls"][:length], 9025)
    mask = grad <= 200 + 1e-9
    t = np.mean([r["elapsed_time"][:length] for r in runs], axis=0)[mask]
    acc = 100 * np.mean([r["test_accuracy"][:length] for r in runs], axis=0)[mask]
    return t, acc


def walltime_values() -> list:
    """
    概要: 図3 の数値（4.3節，回答書 A-3.2，A-3.5）．精度は平均の曲線で，指定の時刻以下の最後の評価点の値である．
        1エポックの時間は，seed ごとの `elapsed_time` の2エポック目以降の増分の中央値の5シードの平均（表XI と同じ）．
    引数: なし．
    戻り値: rows (list of dict)．
    """
    stats = {}
    for label, name in WALLTIME_SERIES:
        runs = walltime_runs(label)
        t, acc = walltime_curve(runs)
        per_seed = [float(np.median(np.diff(np.asarray(r["elapsed_time"])[1:]))) for r in runs]
        reach = np.nonzero(acc >= 40.0)[0]
        stats[name] = {"epoch": np.mean(per_seed), "spread": (max(per_seed) - min(per_seed)) / np.mean(per_seed),
                       "budget": t[-1], "acc": acc[-1], "a300": acc[t <= 300][-1], "a600": acc[t <= 600][-1],
                       "t40": t[reach[0]] if reach.size else None, "t0": float(np.mean([r["elapsed_time"][0] for r in runs]))}
    asa, svrg, nfg, sgd = (stats[k] for k in ("ASA-SVRG (continue)", "SVRG", "NFG-SVRG", "SGD"))
    return [row("4.3", "accuracy at 300 s, ASA-SVRG (continue) vs SVRG [%]", "29.5 vs 25.7",
                f"{asa['a300']:.1f} vs {svrg['a300']:.1f}"),
            row("4.3", "accuracy at 600 s, ASA-SVRG (continue) vs SVRG [%]", "38.5 vs 30.2",
                f"{asa['a600']:.1f} vs {svrg['a600']:.1f}"),
            row("4.3, A-3.2", "time to reach a test accuracy of 40%, SGD vs ASA-SVRG (continue) [s]", "565 vs 671",
                f"{sgd['t40']:.0f} vs {asa['t40']:.0f}"),
            row("4.3", "wall-clock time at the budget over the five series [s]", "1067–1203",
                span([s["budget"] for s in stats.values()], "{:.0f}")),
            row("4.3", "initial full gradient of SVRG (elapsed time at s = 0) [s]", "about 8",
                f"{svrg['t0']:.1f}"),
            row("4.3", "max − min of the time per epoch over the five rounds, relative to the mean", "at most 3.7%",
                f"{max(s['spread'] for s in stats.values()):.1%}"),
            row("4.3", "time per epoch: ASA-SVRG (continue), SVRG, NFG-SVRG [s]", "10.82, 17.91, 10.67",
                f"{asa['epoch']:.2f}, {svrg['epoch']:.2f}, {nfg['epoch']:.2f}"),
            row("4.3", "ASA-SVRG (continue) / SVRG; / NFG-SVRG", "0.60; 1.01",
                f"{asa['epoch'] / svrg['epoch']:.2f}; {asa['epoch'] / nfg['epoch']:.2f}"),
            row("4.4", "time per epoch of ASA-SVRG (reset), ImageWoof, mini-batch 128 [s]", "10.85",
                f"{stats['ASA-SVRG (reset)']['epoch']:.2f}")]


# ---------------------------------------------------------------- 4.4節

def epoch_time(log_path: str) -> float:
    """
    概要: 1回の計測の1エポックの時間（2〜4エポック目の平均．表XI と同じ）．
    引数: log_path (str)．
    戻り値: seconds (float)．
    """
    log = load_json(log_path)
    total = np.asarray(log["time_optimizer"]) + np.asarray(log["time_svrg_full_grad"])
    epochs = list(log["epoch"])
    return float((total[epochs.index(4)] - total[epochs.index(1)]) / 3)


def time_table() -> tuple:
    """
    概要: 表XI の1エポックの時間と，繰り返しの計測の（最大 − 最小）÷ 平均の最大を求める．ImageWoof・ミニバッチ128 の表の値は
        図3 の実行から求める．繰り返しの計測の差は，論文の表の作成時（`make_report095_time_table.py`）と同じく，3回ずつ計測した
        全ての組（ImageWoof・ミニバッチ128 の計測を含む 2 × 3 × 4 = 24 組）で求める．
    引数: なし．
    戻り値: (times, spread) の組．times は {(データセット, ミニバッチ): {列名: 秒}}，spread は (最大の比, 設定の説明) の組．
    """
    times, spreads = {}, []
    for dataset, bs in ((d, b) for d in ("cifar10", "imagewoof") for b in (32, 128, 512)):
        cells = {}
        for label, column, _ in TIME_METHODS:
            root = os.path.join(RESULTS, dataset, IMAGE_CONDITION.format(bs), "epoch_time", label)
            reps = [epoch_time(os.path.join(root, f"rep{r}", "log.json")) for r in range(TIME_REPEATS)]
            spreads.append(((max(reps) - min(reps)) / np.mean(reps), f"{dataset}, mini-batch {bs}, {column}"))
            if (dataset, bs) == ("imagewoof", 128):
                per_seed = [float(np.median(np.diff(np.asarray(r["elapsed_time"])[1:]))) for r in walltime_runs(label)]
                cells[column] = float(np.mean(per_seed))
            else:
                cells[column] = float(np.mean(reps))
        times[(dataset, bs)] = cells
    return times, max(spreads)


def sgd_interval_two() -> list:
    """
    概要: SGD の揺らぎ（表X の定義）を評価点1つおき（間隔2．偶数番目と奇数番目の2通り）で計算し直した値（4.4節，回答書 A-3.2．
        E13 の集計の `sgd_fluctuation_table` と同じ）．
    引数: なし．
    戻り値: values (list of float)．ミニバッチ128・512 の4設定 × 2通りの，5シードの平均 [ポイント]．
    """
    values = []
    for setting in nonconvex_results.NONCONVEX_SETTINGS:
        dataset, _, n_train, bs, _, _, budget = setting
        if bs == 32:
            continue
        logs = nonconvex_results.load_logs(fig_batch_sizes.method_dir(_REPO_ROOT, setting, "SGD")[0])
        for offset in (0, 1):
            per_seed = [every_other_change(log, n_train, budget, offset) for log in logs.values()]
            values.append(100 * float(np.mean(per_seed)))
    return values


def every_other_change(log: dict, n_train: int, budget: float, offset: int) -> float:
    """
    概要: 評価点を1つおき（添字 offset, offset + 2, ...）に間引いた系列で，表X と同じ揺らぎ（予算の後半の
        連続する評価点の精度の差の絶対値の平均）を求める．
    引数: log (dict)．n_train (int)．budget (float)．offset (int)．0 または 1．
    戻り値: change (float)．精度の単位（0〜1）．
    """
    grad = grad_per_n(log["oracle_calls"], n_train)[offset::2]
    acc = np.asarray(log["test_accuracy"], dtype=np.float64)[offset::2]
    pairs = [abs(acc[i] - acc[i - 1]) for i in range(1, len(acc))
             if budget / 2 <= grad[i - 1] and grad[i] <= budget + 1e-9]
    return float(np.mean(pairs))


def divergence(dataset: str, bs: int, method: str) -> tuple:
    """
    概要: ミニバッチ32 の打ち切られた試行の数と，打ち切られなかった試行の最後の学習損失を返す．
    引数: dataset (str)．bs (int)．method (str)．`fig_batch_sizes.RESULT_LABELS` のキー．
    戻り値: (n_terminated, final_losses) の組．
    """
    setting = next(s for s in nonconvex_results.NONCONVEX_SETTINGS if s[0] == dataset and s[3] == bs)
    path, planned = fig_batch_sizes.method_dir(_REPO_ROOT, setting, method)
    logs = nonconvex_results.load_logs(path)
    terminated = [len(log["epoch"]) < planned + 1 for log in logs.values()]
    finals = [float(log["train_loss"][-1]) for log, t in zip(logs.values(), terminated) if not t]
    return sum(terminated), finals


def batch_size_values() -> list:
    """
    概要: 4.4節の数値（表IX の差，SGD の評価間隔2の揺らぎ，1勾配あたりの時間，計測の差，ミニバッチ32 の発散）．
    引数: なし．
    戻り値: rows (list of dict)．
    """
    agg = fig_batch_sizes.aggregate(_REPO_ROOT)

    def acc(dataset, bs, method):
        # 本文の差は，表IX の表示の桁（0.1）に丸めた値の差である
        return round(fig_batch_sizes.find(agg, dataset, bs, method)["acc"][0], 1)

    settings = [(d, b) for d in ("CIFAR-10", "ImageWoof") for b in (128, 512)]
    vs_sgd = [acc(d, b, "ASA_SVRG") - acc(d, b, "SGD") for d, b in settings]
    vs_svrg = [acc(d, b, "ASA_SVRG") - acc(d, b, "SVRG") for d, b in settings]
    vs_reset = [acc(d, b, "ASA_SVRG") - acc(d, b, "ASA_SVRG_reset") for d, b in settings]
    times, spread = time_table()
    per_grad = [times[k][col] / n / (times[k]["SGD"] / 1) - 1 for k in times for _, col, n in TIME_METHODS[1:]]
    asa_svrg = {k: times[k]["ASA-SVRG"] / times[k]["SVRG"] for k in times}
    def fluct(method):
        # 本文の範囲は，表X の表示の桁（0.01）に丸めた値の範囲である
        return span([round(fig_batch_sizes.find(agg, d, b, method)["change"][0], 2) for d, b in settings])

    rows = [row("4.4", "ASA-SVRG (continue) − SGD, mini-batch 128 and 512 [points]", "−1.0 to +3.3", span(vs_sgd, "{:+.1f}")),
            row("4.4", "ASA-SVRG (continue) − SVRG [points]", "3.5–9.1", span(vs_svrg, "{:.1f}")),
            row("4.4", "ASA-SVRG (continue) − ASA-SVRG (reset) [points]", "3.9–8.6", span(vs_reset, "{:.1f}")),
            row("4.4, A-3.2", "fluctuation of SGD with evaluation interval 2, mini-batch 128 and 512 [points]¹", "0.19–2.83",
                span(sgd_interval_two())),
            row("4.4", "fluctuation (Table X), mini-batch 128 and 512: ASA-SVRG (continue); SGD; SVRG; NFG-SVRG [points]",
                "0.09–0.22; 0.20–3.05; 0.88–1.68; 1.94–2.59",
                "; ".join(fluct(m) for m in ("ASA_SVRG", "SGD", "SVRG", "NFG_SVRG"))),
            row("4.4", "fluctuation (Table X), mini-batch 128 and 512: ASA-SVRG (reset) [points]", "0.12–0.45",
                fluct("ASA_SVRG_reset"))]
    rows += [row("4.4", "time per epoch divided by the gradient computations per epoch, relative to SGD", "−12% to +19%",
                 span(np.array(per_grad) * 100, "{:+.0f}%")),
             row("4.4, A-1", "time per epoch, ASA-SVRG / SVRG (all settings)", "0.59–0.74", span(asa_svrg.values())),
             row("5", "same, mini-batch 128 and 512", "0.59–0.72",
                 span([v for (_, b), v in asa_svrg.items() if b != 32])),
             row("4.4", "max − min of the three repeated measurements relative to their mean (max over the 24 cases)",
                 "within 10%", f"{spread[0]:.0%} ({spread[0]:.2%}, {spread[1]})")]
    for method, name, paper in (("ASA_SVRG_reset", "ASA-SVRG (reset)", "2 of 5; 10²–10⁶"),
                                ("ASA_SVRG", "ASA-SVRG (continue)", "3 of 5; 10⁴–10⁵")):
        n_term, finals = divergence("CIFAR-10", 32, method)
        rows.append(row("4.4, B.2", f"CIFAR-10, mini-batch 32, {name}: terminated trials; final training loss of the others",
                        paper, f"{n_term} of 5; " + ", ".join(f"{v:.1e}" for v in finals)))
    return rows


# ---------------------------------------------------------------- 付録B

def a9a_runs(label: str) -> list:
    """
    概要: a9a（MSE 損失，random reshuffling）の1手法の5シードを読み込む．
    引数: label (str)．手法のディレクトリ名．
    戻り値: runs (list of dict)．各要素は `x` と `log`．
    """
    paths = sorted(glob.glob(os.path.join(RESULTS, "a9a", "mse_random_reshuffle_eta*", label, "*", "log.json")))
    assert len(paths) == 5, (label, len(paths))
    runs = []
    for path in paths:
        log, config = load_json(path), load_json(os.path.join(os.path.dirname(path), "config.json"))
        runs.append({"log": log, "x": grad_per_n(log["oracle_calls"], config["N_train"])})
    return runs


def at_grad(run: dict, key: str, target: float) -> float:
    """
    概要: $ \\#\\mathrm{grad}/N \\le $ `target` の最後の評価点の値を返す．
    引数: run (dict)．key (str)．target (float)．
    戻り値: value (float)．
    """
    index = int(np.nonzero(run["x"] <= target + 1e-9)[0][-1])
    return float(run["log"][key][index])


def appendix_values() -> list:
    """
    概要: 付録B.1（a9a，MSE）と付録B.2・B.3（ミニバッチ32）の数値．
    引数: なし．
    戻り値: rows (list of dict)．
    """
    series = {"ASA-SVRG_continue": "ASA-SVRG (continue)", "ASA-SVRG_reset": "ASA-SVRG (reset)",
              "NFG-SVRG_final": "NFG-SVRG", "SVRG_final": "SVRG", "SGD": "SGD"}
    runs = {name: a9a_runs(label) for label, name in series.items()}
    grad30 = {name: np.mean([at_grad(r, "grad_norm_sq", 30) for r in rs]) for name, rs in runs.items()}
    acc30 = {name: 100 * np.mean([at_grad(r, "accuracy", 30) for r in rs]) for name, rs in runs.items()}
    cont = runs["ASA-SVRG (continue)"]
    rows = [row("B.1", "a9a (MSE): ‖∇f(z_s)‖² at #grad/N = 30, ASA-SVRG (continue); SVRG", "about 10⁻⁶; about 10⁻⁷",
                f"{grad30['ASA-SVRG (continue)']:.1e}; {grad30['SVRG']:.1e}"),
            row("B.1", "a9a (MSE): test accuracy at #grad/N = 30, SVRG, NFG-SVRG, ASA-SVRG (reset), SGD [%]", "84.1–85.0",
                span([v for k, v in acc30.items() if k != "ASA-SVRG (continue)"], "{:.1f}")),
            row("B.1", "a9a (MSE): test accuracy at #grad/N = 30, ASA-SVRG (continue) [%]", "79.3",
                f"{acc30['ASA-SVRG (continue)']:.1f} (seeds: "
                + ", ".join(f"{100 * at_grad(r, 'accuracy', 30):.1f}" for r in cont) + ")")]
    # #grad/N = 30 で精度が 80% 未満の seed の内訳（論文の作業時の確認と同じ見方）：
    # 停止は，最後の評価点の勾配のノルムの2乗が 10⁻¹² 未満（MSE 損失の勾配が消えた）の seed である．
    # 停滞は，それ以外の seed で，#grad/N = 30 を含み精度が #grad/N = 30 の値から 1 ポイント以内に留まる評価点の連続する区間である．
    status = []
    for seed, r in enumerate(cont):
        acc30 = at_grad(r, "accuracy", 30)
        if acc30 >= 0.8:
            continue
        grad_last = float(r["log"]["grad_norm_sq"][-1])
        if grad_last < 1e-12:
            status.append(f"seed {seed}: stopped at {100 * acc30:.1f}% (‖∇f‖² = {grad_last:.0e} at the end)")
            continue
        acc = np.asarray(r["log"]["accuracy"], dtype=np.float64)
        i30 = int(np.nonzero(r["x"] <= 30 + 1e-9)[0][-1])
        inside = np.abs(acc - acc30) <= 0.01
        lo, hi = i30, i30
        while lo > 0 and inside[lo - 1]:
            lo -= 1
        while hi < acc.size - 1 and inside[hi + 1]:
            hi += 1
        status.append(f"seed {seed}: stalled at about {100 * acc30:.0f}% for #grad/N = {r['x'][lo]:.0f}–{r['x'][hi]:.0f}, "
                      f"{100 * acc[hi + 1]:.1f}% at {r['x'][hi + 1]:.0f}")
    rows.append(row("B.1", "a9a (MSE), ASA-SVRG (continue): seeds below 80% at #grad/N = 30",
                    "two stopped; one stalled at about 76% until #grad/N ≈ 42", "; ".join(status)))
    for dataset, bs, budget in (("CIFAR-10", 32, 20), ("ImageWoof", 32, 30)):
        setting = next(s for s in nonconvex_results.NONCONVEX_SETTINGS if s[0] == dataset and s[3] == bs)
        for method in ("ASA_SVRG", "ASA_SVRG_reset", "NFG_SVRG"):
            logs = nonconvex_results.load_logs(fig_batch_sizes.method_dir(_REPO_ROOT, setting, method)[0])
            x, mean, _ = fig_batch_sizes.curve(logs, "test_accuracy", setting[2], 0.0, budget)
            i = int(np.argmax(mean))
            # 近似誤差の最大は seed ごとに求めて範囲を示す（論文の作業時の確認と同じ）
            err = [float(np.nanmax(np.asarray(l["approx_error"], dtype=np.float64))) for l in logs.values()]
            if (dataset, method) == ("ImageWoof", "NFG_SVRG"):
                late = mean[x >= budget / 3]
                rows.append(row("B.3", "ImageWoof, mini-batch 32, NFG-SVRG: mean test accuracy for #grad/N ≥ 10 [%]",
                                "stagnates at 10–14", span(100 * late, "{:.1f}")))
                continue
            rows.append(row("B.2" if dataset == "CIFAR-10" else "B.3",
                            f"{dataset}, mini-batch 32, {fig_batch_sizes.RESULT_LABELS[method]}: peak of the mean test "
                            "accuracy [%] at #grad/N; max approximation error", PAPER_PEAKS[(dataset, method)],
                            f"{100 * mean[i]:.1f} at {x[i]:.0f}; per seed {span(err, '{:.1e}')}"))
    setting = next(s for s in nonconvex_results.NONCONVEX_SETTINGS if s[0] == "CIFAR-10" and s[3] == 32)
    nfg = nonconvex_results.load_logs(fig_batch_sizes.method_dir(_REPO_ROOT, setting, "NFG_SVRG")[0])
    svrg = nonconvex_results.load_logs(fig_batch_sizes.method_dir(_REPO_ROOT, setting, "SVRG")[0])
    # 予算の終わりの勾配のノルムの比（論文の作業時の確認と同じ定義）：NFG-SVRG は記録の最後の評価点
    # （ログの #grad/N = 24），SVRG はログの oracle_calls/N がそれ以下の最後の評価点（22）である
    ratios = []
    for seed in nfg:
        xa = np.asarray(nfg[seed]["oracle_calls"], dtype=np.float64) / 50000
        xb = np.asarray(svrg[seed]["oracle_calls"], dtype=np.float64) / 50000
        ib = int(np.nonzero(xb <= xa[-1] + 1e-9)[0][-1])
        ratios.append(np.sqrt(nfg[seed]["full_grad_norm_sq"][-1] / svrg[seed]["full_grad_norm_sq"][ib]))
    rows.append(row("B.2", "CIFAR-10, mini-batch 32: ‖∇f(z_s)‖ of NFG-SVRG / SVRG at the end of the budget (per seed)",
                    "about 1/400–1/700", "1/" + span([1 / r for r in ratios], "{:.0f}")))
    return rows


# 付録B.2・B.3 の論文の値：(データセット, 手法) -> 精度の山と近似誤差の記述
PAPER_PEAKS = {("CIFAR-10", "ASA_SVRG"): "about 40–45 at ≈6; 10⁸–10⁹",
               ("CIFAR-10", "ASA_SVRG_reset"): "about 40–45 at ≈6; 10⁸–10⁹",
               ("CIFAR-10", "NFG_SVRG"): "about 41 at ≈4; small",
               ("ImageWoof", "ASA_SVRG"): "about 35 at ≈28; increases sharply at the end",
               ("ImageWoof", "ASA_SVRG_reset"): "improves steadily",
               ("ImageWoof", "NFG_SVRG"): ""}


def to_markdown(rows: list) -> list:
    """
    概要: 行を Markdown の表にする．
    引数: rows (list of dict)．
    戻り値: lines (list of str)．
    """
    lines = ["| Section | Quantity | Paper | Computed from `results/` |", "|---|---|---|---|"]
    lines += [f"| {r['section']} | {r['quantity']} | {r['paper']} | {r['computed']} |" for r in rows]
    return lines


def main() -> None:
    """
    概要: コマンドライン引数を読み，全ての数値を計算して Markdown で保存する．
    引数: なし．
    戻り値: なし．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=os.path.join(_THIS_DIR, "tables", "text_values.md"))
    args = parser.parse_args()
    sections = [("Section 4.1 and replies A-2, B-2.2, B-4: Mushroom", mushroom_values),
                ("Section 4.2 and reply A-3.4: CIFAR-10, mini-batch size 128", cifar10_bs128_values),
                ("Section 4.3 and replies A-3.2, A-3.5: ImageWoof, wall-clock time", walltime_values),
                ("Section 4.4: effect of the mini-batch size", batch_size_values),
                ("Appendix B", appendix_values)]
    lines = ["# Values quoted in the text of the paper and in the reply to the reviewers", "",
             "Generated by `python paper/text_values.py` from the logs in `results/`. The column \"Paper\" quotes the "
             "rounded value in the paper or in the reply (section numbers refer to the paper; A-* and B-* refer to the "
             "replies to Reviewers A and B). Values in Tables V–XI are in `tables.md`.", ""]
    for title, function in sections:
        lines += [f"## {title}", ""] + to_markdown(function()) + [""]
    lines += ["¹ For ImageWoof with mini-batch size 128, the value in the paper (2.83) was computed from an earlier SGD run "
              "with the same setting, whose fluctuation in Table X (3.05 ± 0.17) is the same as that of the SGD run in "
              "`results/` (the run of Fig. 3); with the latter, the two offsets give 2.76 and 2.86.",
              "",
              "² The value in the reply (about 30%, 0.31 before rounding) was computed when all five seeds used the constants of "
              "seed 0; with the per-seed constants in `results/`, the same definition, |reset − continue| / reset, gives 32%.",
              "",
              "³ The first range divides the smallest and largest SGD floors by the largest and smallest floors of the five "
              "configurations over all three values of ρ, as in the computation used for the paper; the range in parentheses "
              "compares the floors at the same ρ.", ""]
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
