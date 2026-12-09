# ASA-SVRG: Averaged Snapshots and Approximated Full Gradients for SVRG

[English](README.md) | 日本語

本リポジトリは，次の論文の実装，実験のプログラム，および全ての実験結果を収めたものである．

> Ryo Yamatomi, Suguru Asai, and Hiroshi Ninomiya,
> "Averaged Snapshots and Approximated Full Gradients for the Stochastic Variance-Reduced Gradient Method,"
> *Nonlinear Theory and Its Applications, IEICE (NOLTA)*.

論文の全ての図（図1〜3，図B-1〜B-6），実験結果の全ての表（表V〜XI），論文の本文と査読への回答書に書いた実験の数値は，`results/` のログから作り直すことができる．また，全ての実験は `experiments/` のプログラムで再実行できる．

## 手法

| 手法 | スナップショット $\mathbf z_{s+1}$ | 全勾配の推定 $\mathbf g_{s+1}$ | クラス（`experiments/common/optimizers/`） |
|---|---|---|---|
| SVRG（Algorithm 1） | 内側ループのパラメータの random／final／average | 全勾配 $\nabla f(\mathbf z_{s+1})$ | `SVRG`（random），`SVRGFinalPoint`（final），`SVRGAverage`（average） |
| NFG-SVRG（Algorithm 2） | random／final | 前の内側ループの確率的勾配の平均 | `NFGSVRG`（random），`NFGSVRGFinalPoint`（final） |
| **ASA-SVRG**（Algorithm 3，提案手法） | 内側ループのパラメータの平均 | 前の内側ループの確率的勾配の平均 | `ASASVRG` |
| SGD | — | — | `SGD` |

各内側ループの開始点は `inner_start` で選ぶ．`snapshot` は **reset**（$\mathbf w_s^0 = \mathbf z_s$，Algorithm 1〜3 と同じ），`last_iterate` は **continue**（$\mathbf w_s^0 = \mathbf w_{s-1}^K$）である．
ASA-SVRG は [`experiments/common/optimizers/asa_svrg.py`](experiments/common/optimizers/asa_svrg.py) のクラス `ASASVRG` として実装されている．プログラムと `config.json` では，この手法を `ASA_SVRG` と呼ぶ．

## リポジトリの構成

```text
ASA-SVRG/
├── experiments/                  # 実験のプログラム（各実験の train.py，data.py，model.py）
│   ├── common/                   # 最適化手法，学習の共通処理，results/ の配置の規則（result_layout.py）
│   ├── mushroom/rho_sampling/    # 4.1節
│   ├── cifar10/                  # 4.2節，4.4節，付録B.2
│   ├── imagewoof/                # 4.3節，4.4節，付録B.3
│   ├── timing/epoch_time/        # 4.4節（表XI）
│   └── a9a/                      # 付録B.1
├── results/                      # 全ての試行の log.json と config.json（「結果の配置」を参照）
├── paper/                        # 論文の図表を作り直すスクリプト
│   ├── make_figures.py           # -> paper/figures/（図1〜3，図B-1〜B-6，PDF と PNG）
│   ├── make_tables.py            # -> paper/tables/tables.md（表V〜XI）
│   ├── text_values.py            # -> paper/tables/text_values.md（本文と回答書の数値）
│   ├── figures/                  # results/ から作った図（論文の図と同一）
│   └── tables/                   # results/ から作った表
├── tools/compare_logs.py         # 再実行のログと results/ のログを比較する
├── tests/                        # pytest
├── requirements.txt              # 実験の環境
└── requirements_paper.txt        # 図表を作り直すための最小限の環境
```

## 結果の配置

全ての試行は次の場所に保存されている．

```text
results/{データセット}/{手法間で共通の条件}/{手法}/{シード}/{config.json, log.json}
results/{データセット}/{手法間で共通の条件}/epoch_time/{手法}/rep{r}/{config.json, log.json}   # 表XI
```

| データセット | 手法間で共通の条件 | 例 |
|---|---|---|
| `mushroom` | `{サンプリング方式}_rho{ρ}` | `random_reshuffle_rho298.4` |
| `a9a` | `{損失}_{サンプリング方式}_eta{η}` | `bce_uniform_with_replacement_eta8.543689e-02` |
| `cifar10`，`imagewoof` | `bs{ミニバッチサイズ}_lr{学習率}_lambda{λ}` | `bs128_lr0.001_lambda0.0005` |

サンプリング方式は `random_reshuffle`（random reshuffling）または `uniform_with_replacement`（独立一様サンプリング）である．
手法のディレクトリ名は `{手法}_{スナップショット}_{開始点}` である．スナップショットは `random`，`final`，`average` のいずれか，開始点は `reset` または `continue` である．

| 手法 | random | final | average |
|---|---|---|---|
| SVRG | `SVRG_random_reset`，`SVRG_random_continue` | `SVRG_final` | `SVRG_average_reset`，`SVRG_average_continue` |
| NFG-SVRG | `NFG-SVRG_random_reset`，`NFG-SVRG_random_continue` | `NFG-SVRG_final` | — |
| ASA-SVRG | — | — | `ASA-SVRG_reset`，`ASA-SVRG_continue` |
| SGD | `SGD` | | |

final のスナップショットでは reset と continue が同じ計算になるため，開始点を省く．エポック数は手法によって異なり（$\#\mathrm{grad}/N$ が計算予算に達するように定める），`config.json` に記録されている．
この規則は [`experiments/common/result_layout.py`](experiments/common/result_layout.py) に実装されており，全ての `train.py` はこの配置で結果を書き出す．

## 論文と本リポジトリの対応

| 論文 | 結果 | プログラム |
|---|---|---|
| 図1，表V，VI，VII | `results/mushroom/*`（10構成と SGD．random reshuffling は7つの $\rho$，一様サンプリングは3つの $\rho$） | `experiments/mushroom/rho_sampling` |
| 本文と回答書の数値 | `results/*` | `paper/text_values.py`，`paper/mushroom_gradient_variance.py`，`paper/a9a_uniform_floor.py`（後述） |
| 図2，表VIII | `results/cifar10/bs128_lr0.001_lambda0.0005/*` | `experiments/cifar10/reset_continue_bs128`（SVRG・NFG-SVRG の random，ASA-SVRG），`snapshot_factorial_bs128`（SVRG・NFG-SVRG の final，SVRG の average・reset），`svrg_average_continue_bs128`（SVRG の average・continue），`batch_sizes`（SGD） |
| 図3 | `results/imagewoof/bs128_lr0.001_lambda0.0005/{SGD,SVRG_final,NFG-SVRG_final,ASA-SVRG_reset,ASA-SVRG_continue}` | `experiments/imagewoof/walltime_bs128`（5手法をシードごとに1周ずつ交互に実行） |
| 表IX，X，図B-3，B-4 | `results/cifar10/bs{32,128,512}_lr0.001_lambda0.0005/{SGD,SVRG_final,NFG-SVRG_final,ASA-SVRG_reset,ASA-SVRG_continue}` | `experiments/cifar10/batch_sizes`（SGD，ミニバッチ32・512 の ASA-SVRG の continue），`final_snapshot_bs32_512`，`asa_reset_bs32_512`，および上記のミニバッチ128 のプログラム |
| 表IX，X，図B-5，B-6 | `results/imagewoof/bs{32,128,512}_lr0.001_lambda0.0005/{同じ5手法}` | `experiments/imagewoof/batch_sizes`（SGD，ASA-SVRG の continue），`final_snapshot`，`asa_reset_bs32_512`，`walltime_bs128` |
| 表XI | `results/{cifar10,imagewoof}/bs*/epoch_time/*`（ImageWoof・ミニバッチ128 は図3 と同じ実行） | `experiments/timing/epoch_time` |
| 図B-1（MSE 損失） | `results/a9a/mse_random_reshuffle_eta1.530030e-01/*` | `experiments/a9a/main`，`experiments/a9a/supplement`（ASA-SVRG の continue） |
| 図B-2（BCE 損失） | `results/a9a/bce_*/*` | `experiments/a9a/main`，`experiments/a9a/supplement`（SVRG・NFG-SVRG の random），`experiments/a9a/bce_uniform`（一様サンプリング） |

`results/` の各セルは，ちょうど1つのプログラムを既定のオプションで実行して作られたものであり，各試行は1度だけ現れる．
試行を作った実験は，その `config.json` の `experiment` に記録されている．`experiments/mushroom/rho_sampling` の試行は，シード0が `ex006_e1_mushroom_rho_sampling`，シード1〜4が `ex018_e13_mushroom_per_seed_constants` と記録されている．どちらも現在の `train.py` の計算であり，$L$，$\lambda = \mu$，$\eta$ をシードごとにその学習データから求める（$L = 31.44$〜$32.89$）ため，全てのシードで $\rho$ が指定した値になる．各試行の学習率は `config.json` にある．
論文に載せていないセルもある（例：CIFAR-10 と ImageWoof の random スナップショットの SVRG・NFG-SVRG）．`imagewoof/bs512_lr0.001_lambda0.0005/{SVRG,NFG-SVRG}_random_reset` にはシード0だけがある．
`cifar10/bs{32,512}` と `imagewoof/bs{32,128,512}` の `*_random_continue` と `ASA-SVRG_continue`（ImageWoof・ミニバッチ128 を除く）は `batch_sizes/train.py` で実行したものである．これらの `config.json` には `inner_start` の項目が無いが，開始点は continue である．

## 環境構築

実験は Linux 上で Python 3.12，PyTorch 2.11.0（CUDA 12.8），torchvision 0.26.0 を用いて行った．CIFAR-10 と ImageWoof の実験には NVIDIA の GPU を用いる．

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`results/` から図表を作り直すだけであれば，GPU の環境は不要である．

```bash
pip install -r requirements_paper.txt
```

データセットは初回の実行時に `datasets/` へ自動でダウンロードされる：Mushroom（UCI Machine Learning Repository），a9a（LIBSVM Data），CIFAR-10（torchvision），ImageWoof（`imagewoof2-320`，fast.ai）．

## 図表の作り直し

```bash
python paper/make_figures.py   # 図1〜3，図B-1〜B-6 -> paper/figures/
python paper/make_tables.py    # 表V〜XI -> paper/tables/tables.md
```

matplotlib 3.11.2（`requirements_paper.txt`）を用いると，作られる図は論文の図と画素単位で一致する．他の版の matplotlib でも同じ曲線が描かれるが，目盛りの表示がわずかに異なる．
表V〜XI に無い，論文の本文と査読への回答書に書いた実験の数値（個々の試行の縮小率 $r_c$，図1(B) のテストの正解数の一致，学習が崩れた NFG-SVRG の勾配のノルム，図3 の 300 s・600 s での精度，1勾配あたりの時間など）は，次のコマンドで計算できる．

```bash
python paper/text_values.py    # -> paper/tables/text_values.md（各値を論文の丸めた値と並べる）
```

$\sigma^2/K$ と一様サンプリングで観測された誤差床（4.1節，付録B.1）の値は，次のコマンドで計算できる（`mushroom_gradient_variance.py` は実験のデータの読み込みに PyTorch を使う）．

```bash
python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom paper/tables/mushroom_gradient_variance.md
python paper/a9a_uniform_floor.py --output paper/tables/a9a_uniform_floor.md
```

## 実験の実行

各実験はその `train.py` で実行する．既定では実験の全ての条件とシードを実行し，`results/` に書き出す（`--output-root` で変更できる．2つの `batch_sizes` のプログラムを除く全てのプログラムで使える）．保存先に指定以上のエポック数の `log.json` が既にある試行は飛ばすため，既定のオプションで実行しても保存されている結果は変わらない．試行を再実行する場合は，`--output-root` で別のディレクトリに書き出し，`tools/compare_logs.py` で比較する．多くのプログラムは `--methods`，`--seeds`，`--epochs`，`--workers`（並列数）も受け付ける．詳しくは `python experiments/<...>/train.py --help` を参照のこと．

```bash
# 4.1節：Mushroom（CPU）．1つの構成を短く実行する例
python experiments/mushroom/rho_sampling/train.py --methods ASA_SVRG --inner-starts last_iterate \
    --rhos 298.4 --samplings random_reshuffle --seeds 0 --epochs 3 --workers 1 --output-root /tmp/rerun
# -> /tmp/rerun/mushroom/random_reshuffle_rho298.4/ASA-SVRG_continue/0/

# 再実行の結果を保存されている結果と比較する（既定はビット単位の一致．異なる環境で再実行した場合は --atol を使う）
python tools/compare_logs.py --new-root /tmp/rerun --reference-root results --atol 1e-12

# 4.3節：ImageWoof，ミニバッチ128（GPU）
python experiments/imagewoof/walltime_bs128/train.py --output-root /tmp/rerun
```

`experiments/cifar10/batch_sizes/train.py` と `experiments/imagewoof/batch_sizes/train.py` はオプションを持たず，`results/` に書き出す（既にある試行は飛ばす）．

### 試行の内容

- `config.json`：試行の設定（手法，`inner_start`，学習率，ミニバッチサイズ，エポック数，$\lambda$，$N_{\mathrm{train}}$，凸の問題では $f(\mathbf w^*)$，実験の ID，多くの GPU の実験ではソフトウェアの版と実行環境）．
- `log.json`：各評価点（初期点と各外側ループの終わり）の値．例えば `oracle_calls`（確率的勾配の計算回数），`objective_gap` または `train_loss`，`accuracy` または `test_accuracy`，`approx_error`（$\|\mathbf e_s\|^2$），時間の計測の実験では `elapsed_time` と `time_*`（秒）．

図の横軸 $\#\mathrm{grad}/N$ は，[`paper/grad_count.py`](paper/grad_count.py) で `oracle_calls` から求める．スナップショットにおける全勾配は，それを使う外側ループで数える（4章）．

## 再現性

- 全てのプログラムは [`experiments/common/machine_learning_utils.py`](experiments/common/machine_learning_utils.py) の `set_seed` で乱数のシードを固定し，決定論的なアルゴリズム（`torch.use_deterministic_algorithms`，`cudnn.deterministic`）を用いる．同じハードウェアとソフトウェアでは，再実行は保存されているログをビット単位で再現する．
- 異なる環境（ハードウェア，GPU の機種，ライブラリの版）では，浮動小数点の値はビット単位では一致しない．凸の問題の実験（Mushroom，a9a）では差は丸め誤差の水準にとどまり，整数の量（`oracle_calls`，正解数）は通常一致する．このような再実行は `tools/compare_logs.py --atol` で比較する．ニューラルネットワークの実験では，最初のパラメータの更新の後に生じる小さな差により，学習の軌跡が乱数のシードの違いと同程度にわずかに異なる．
- 実時間（図3，表XI）はハードウェアに依存する．

## テスト

```bash
pytest tests
```

テストでは，`paper/make_tables.py` と `paper/text_values.py` が `results/` から `paper/tables/tables.md` と `paper/tables/text_values.md` を作り直せること，`paper/make_figures.py` が9つの図を描けること，Mushroom の実験の短い再実行（シード0と1）が保存されている結果と一致することを確かめる．

## 注意

- プログラムのコメントと docstring は日本語で書かれている．各 `train.py` の冒頭に実行のコマンドを示している．
- 学習中に保存したモデルの重み（`best_model.pth`）は含めていない．
