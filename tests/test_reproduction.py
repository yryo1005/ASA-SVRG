"""
公開版のプログラムと結果の整合性を確かめるテスト．

- `tools/compare_logs.py` の比較の規則（エポック数を除いた対応，許容誤差，計測時間の除外）．
- `paper/make_tables.py` が `results/` から，保存されている表（`paper/tables/tables.md`）と同じ表を作ること．
- `paper/text_values.py` が `results/` から，保存されている本文の数値（`paper/tables/text_values.md`）と同じ Markdown を作ること．
- `paper/make_figures.py` が9つの図を作ること．
- Mushroom の実験（`experiments/mushroom/rho_sampling`）を短く再実行すると，`results/` と同じ配置に書き，保存されている結果と一致すること
  （シードごとに定数を求めるため，シード0と1で確かめる．データセットが無い場合は UCI からダウンロードする．実行環境によっては
  丸め誤差の水準で異なりうるため，許容誤差を与える）．

実行方法（リポジトリのルートで）:
    pytest tests
"""

import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
import compare_logs  # noqa: E402


def _write_run(root: str, relative: str, log: dict) -> None:
    """
    概要: テスト用の `log.json` を書き出す．
    引数: root (str)．relative (str)．`{手法}/{条件}/{シード}` の相対パス．log (dict)．
    戻り値: なし．
    """
    os.makedirs(os.path.join(root, relative), exist_ok=True)
    with open(os.path.join(root, relative, "log.json"), "w") as f:
        json.dump(log, f)


def test_compare_logs_matches_prefix_and_ignores_epochs_and_time(tmp_path):
    """エポック数の違う条件のディレクトリが対応し，共通の先頭だけを比べ，計測時間は比べない．"""
    new, ref = str(tmp_path / "new"), str(tmp_path / "ref")
    _write_run(new, "SVRG/inner_snapshot_lr0.1_epochs2/0", {"loss": [1.0, 0.5, 0.25], "elapsed_time": [0, 1, 2]})
    _write_run(ref, "SVRG/inner_snapshot_lr0.1_epochs100/0", {"loss": [1.0, 0.5, 0.25, 0.1], "elapsed_time": [0, 9, 9, 9]})
    rows = compare_logs.compare_roots(new, ref)
    assert [(r["metric"], r["length"], r["exact"]) for r in rows] == [("loss", 3, True)]


def test_compare_logs_tolerance():
    """許容誤差 `atol` 以下の差は一致とみなし，既定（0）ではビット単位の一致を求める．"""
    assert not compare_logs.compare_series([1.0, 1e-16], [1.0, 2e-16])["exact"]
    assert compare_logs.compare_series([1.0, 1e-16], [1.0, 2e-16], atol=1e-12)["exact"]
    assert compare_logs.compare_series([float("nan")], [float("nan")])["exact"]


def test_tables_are_reproduced_from_results(tmp_path):
    """`paper/make_tables.py` が保存されている表と同じ Markdown を作る．"""
    output = tmp_path / "tables.md"
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "paper", "make_tables.py"), "--output", str(output)],
                   check=True, capture_output=True, cwd=REPO_ROOT)
    with open(os.path.join(REPO_ROOT, "paper", "tables", "tables.md"), encoding="utf-8") as f:
        expected = f.read()
    assert output.read_text(encoding="utf-8") == expected


def test_text_values_are_reproduced_from_results(tmp_path):
    """`paper/text_values.py` が保存されている本文の数値と同じ Markdown を作る．"""
    output = tmp_path / "text_values.md"
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "paper", "text_values.py"), "--output", str(output)],
                   check=True, capture_output=True, cwd=REPO_ROOT)
    with open(os.path.join(REPO_ROOT, "paper", "tables", "text_values.md"), encoding="utf-8") as f:
        expected = f.read()
    assert output.read_text(encoding="utf-8") == expected


def test_figures_are_drawn_from_results(tmp_path):
    """`paper/make_figures.py` が9つの図（PDF と PNG）を作る．"""
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "paper", "make_figures.py"), "--output-dir", str(tmp_path)],
                   check=True, capture_output=True, cwd=REPO_ROOT)
    pdfs = sorted(p.name for p in tmp_path.glob("*.pdf"))
    assert len(pdfs) == 9 and all((tmp_path / p).stat().st_size > 0 for p in pdfs)
    assert not (tmp_path / "_work").exists()


@pytest.mark.parametrize("method, inner_start, seed", [("SVRG_random", "snapshot", 0), ("ASA_SVRG", "last_iterate", 0),
                                                       ("SVRG_average", "snapshot", 0), ("ASA_SVRG", "snapshot", 1)])
def test_mushroom_short_rerun_matches_results(tmp_path, method, inner_start, seed):
    """Mushroom（$ \\rho = 298.4 $，random reshuffling）を2外側ループ実行し，保存された結果と比べる（学習率もシードごとに一致する）．"""
    env = dict(os.environ, OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "experiments", "mushroom", "rho_sampling", "train.py"),
                    "--methods", method, "--inner-starts", inner_start, "--rhos", "298.4",
                    "--samplings", "random_reshuffle", "--seeds", str(seed), "--epochs", "2", "--workers", "1",
                    "--output-root", str(tmp_path)], check=True, capture_output=True, cwd=REPO_ROOT, env=env)
    runs = [d for d, _, files in os.walk(tmp_path) if "log.json" in files]
    relative = os.path.relpath(runs[0], tmp_path)
    assert len(runs) == 1 and relative.startswith("mushroom/random_reshuffle_rho298.4/") and relative.endswith(f"/{seed}")
    rows = compare_logs.compare_roots(str(tmp_path), os.path.join(REPO_ROOT, "results"), atol=1e-12)
    assert rows and all(r["exact"] for r in rows), compare_logs.format_rows([r for r in rows if not r["exact"]])
    with open(os.path.join(runs[0], "config.json")) as f:
        new = json.load(f)
    with open(os.path.join(REPO_ROOT, "results", relative, "config.json")) as f:
        stored = json.load(f)
    assert all(abs(new[k] - stored[k]) <= 1e-12 * abs(stored[k]) for k in ("eta", "reg_lambda", "L", "f_star"))
