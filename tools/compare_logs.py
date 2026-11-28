"""
再実行した結果のログ（`log.json`）を，`results/` に保存されている結果と比較するスクリプト．

再実行の結果のディレクトリ（`--new-root`）の下の各 `log.json` について，保存された結果（`--reference-root`）の
同じ手法・条件・シードのログを探し，共通する先頭の評価点について全ての数値の指標を比較する．
対応は `--new-root` と `--reference-root` からの相対パス（`{データセット}/{条件}/{手法}/{シード}`）で取る．
ディレクトリ名にエポック数（`_epochs{n}`）を含む配置の結果どうしを比べる場合は，その部分を無視して対応を取る．
計測時間（`elapsed_time`，`time_*`）は実行ごとに変わるため比較しない．
既定ではビット単位の一致を求める．実行環境によっては再実行の結果が丸め誤差の水準で異なりうるため，
その場合は `--atol` で許容する絶対誤差を与える（例：`--atol 1e-12`）．

実行例（リポジトリのルートで）:
    python experiments/mushroom/rho_sampling/train.py --methods ASA_SVRG --rhos 298.4 \\
        --samplings random_reshuffle --seeds 0 --epochs 3 --output-root /tmp/verify/mushroom
    python tools/compare_logs.py --new-root /tmp/verify/mushroom --reference-root results
"""

import argparse
import json
import os
import re

import numpy as np

EPOCHS_PATTERN = re.compile(r"_epochs\d+")
SKIPPED_PREFIXES = ("elapsed_time", "time_")


def normalize(relative_dir: str) -> str:
    """
    概要: 条件のディレクトリの相対パスから，エポック数の部分（`_epochs{n}`）を取り除く．
    引数: relative_dir (str)．`{手法}/{条件}/{シード}` などの相対パス．
    戻り値: key (str)．エポック数を除いた相対パス．
    """
    return EPOCHS_PATTERN.sub("", relative_dir)


def index_logs(root: str) -> dict:
    """
    概要: ディレクトリの下の全ての `log.json` を，エポック数を除いた相対パスで索引付けする．
    引数: root (str)．結果のディレクトリ．
    戻り値: table (dict)．{正規化した相対パス: [log.json のディレクトリ, ...]}．
    """
    table = {}
    for current, _, files in os.walk(root):
        if "log.json" in files:
            key = normalize(os.path.relpath(current, root))
            table.setdefault(key, []).append(current)
    return table


def compare_series(new_values: list, reference_values: list, atol: float = 0.0) -> dict:
    """
    概要: 2つの数値列の共通する先頭部分について，一致するか（絶対誤差が `atol` 以下か）と，最大の絶対誤差を計算する．
    引数: new_values (list of float)．再実行の値．reference_values (list of float)．保存された値．
        atol (float)．許容する絶対誤差（0 ならビット単位の一致を求める）．
    戻り値: result (dict)．`length`（比較した点の数），`exact`（全ての点が一致したか），`max_abs`（最大の絶対誤差）．
    """
    length = min(len(new_values), len(reference_values))
    new_arr = np.asarray(new_values[:length], dtype=np.float64)
    ref_arr = np.asarray(reference_values[:length], dtype=np.float64)
    both_nan = np.isnan(new_arr) & np.isnan(ref_arr)
    diff = np.where(both_nan, 0.0, np.abs(new_arr - ref_arr))
    return {"length": length, "exact": bool(np.all((new_arr == ref_arr) | both_nan | (diff <= atol))),
            "max_abs": float(np.max(diff)) if length else float("nan")}


def numeric_keys(log: dict) -> list:
    """
    概要: ログのうち，数値のリストで，計測時間ではない指標の名前を返す．
    引数: log (dict)．`log.json` の内容．
    戻り値: keys (list of str)．
    """
    keys = []
    for key, values in log.items():
        if key.startswith(SKIPPED_PREFIXES) or not isinstance(values, list) or not values:
            continue
        if all(isinstance(v, (int, float)) or v is None for v in values):
            keys.append(key)
    return sorted(keys)


def compare_roots(new_root: str, reference_root: str, atol: float = 0.0) -> list:
    """
    概要: 再実行の全てのログを保存された結果と比較する．
    引数: new_root (str)．再実行の結果のディレクトリ．reference_root (str)．保存された結果のディレクトリ．
        atol (float)．許容する絶対誤差．
    戻り値: rows (list of dict)．試行と指標ごとの比較の結果．
    """
    reference = index_logs(reference_root)
    rows = []
    for key, new_dirs in sorted(index_logs(new_root).items()):
        candidates = reference.get(key, [])
        if len(candidates) != 1:
            rows.append({"run": key, "metric": "-", "length": 0, "exact": False, "max_abs": float("nan"),
                         "note": f"対応する保存済みのログが {len(candidates)} 個"})
            continue
        with open(os.path.join(new_dirs[0], "log.json")) as f:
            new_log = json.load(f)
        with open(os.path.join(candidates[0], "log.json")) as f:
            ref_log = json.load(f)
        for metric in numeric_keys(new_log):
            if metric not in ref_log:
                continue
            new_values = [float("nan") if v is None else v for v in new_log[metric]]
            ref_values = [float("nan") if v is None else v for v in ref_log[metric]]
            rows.append({"run": key, "metric": metric, **compare_series(new_values, ref_values, atol), "note": ""})
    return rows


def format_rows(rows: list) -> str:
    """
    概要: 比較の結果を Markdown の表にする．
    引数: rows (list of dict)．`compare_roots` の戻り値．
    戻り値: text (str)．
    """
    lines = ["| run | metric | points | match | max abs diff | note |", "|---|---|---:|---|---:|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['metric']} | {r['length']} | {'yes' if r['exact'] else 'no'} | "
                     f"{r['max_abs']:.3e} | {r['note']} |")
    return "\n".join(lines)


def main() -> None:
    """
    概要: コマンドライン引数を読み，比較の結果を表示する．全ての指標が一致すれば終了コード0，そうでなければ1を返す．
    引数: なし．
    戻り値: なし．
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new-root", required=True)
    parser.add_argument("--reference-root", required=True)
    parser.add_argument("--atol", type=float, default=0.0, help="許容する絶対誤差（既定は0．ビット単位の一致）")
    args = parser.parse_args()
    rows = compare_roots(args.new_root, args.reference_root, args.atol)
    print(format_rows(rows))
    all_exact = bool(rows) and all(r["exact"] for r in rows)
    print(f"\n{len(rows)} comparisons, all matched (atol={args.atol:g}): {all_exact}")
    raise SystemExit(0 if all_exact else 1)


if __name__ == "__main__":
    main()
