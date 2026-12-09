# ASA-SVRG: Averaged Snapshots and Approximated Full Gradients for SVRG

English | [日本語](README_ja.md)

This repository contains the implementation, the experiment programs, and the complete experimental results of the paper

> Ryo Yamatomi, Suguru Asai, and Hiroshi Ninomiya,
> "Averaged Snapshots and Approximated Full Gradients for the Stochastic Variance-Reduced Gradient Method,"
> *Nonlinear Theory and Its Applications, IEICE (NOLTA)*.

Every figure (Figs. 1–3 and B-1–B-6), every table of experimental results (Tables V–XI), and the experimental values quoted in the text of the paper and in the reply to the reviewers can be regenerated from the logs in `results/`, and every experiment can be re-run with the programs in `experiments/`.

## Methods

| Method | Snapshot $\mathbf z_{s+1}$ | Full-gradient estimate $\mathbf g_{s+1}$ | Class (`experiments/common/optimizers/`) |
|---|---|---|---|
| SVRG (Algorithm 1) | random / final / average of the inner-loop parameters | full gradient $\nabla f(\mathbf z_{s+1})$ | `SVRG` (random), `SVRGFinalPoint` (final), `SVRGAverage` (average) |
| NFG-SVRG (Algorithm 2) | random / final | average of the stochastic gradients of the previous inner loop | `NFGSVRG` (random), `NFGSVRGFinalPoint` (final) |
| **ASA-SVRG** (Algorithm 3, proposed) | average of the inner-loop parameters | average of the stochastic gradients of the previous inner loop | `ASASVRG` |
| SGD | — | — | `SGD` |

The starting point of each inner loop is selected by `inner_start`: `snapshot` is **reset** ($\mathbf w_s^0 = \mathbf z_s$, as in Algorithms 1–3) and `last_iterate` is **continue** ($\mathbf w_s^0 = \mathbf w_{s-1}^K$).
ASA-SVRG is implemented as the class `ASASVRG` in [`experiments/common/optimizers/asa_svrg.py`](experiments/common/optimizers/asa_svrg.py); in the programs and in `config.json`, the method is called `ASA_SVRG`.

## Repository layout

```text
ASA-SVRG/
├── experiments/                  # experiment programs (train.py, data.py, model.py of each experiment)
│   ├── common/                   # optimizers, training utilities, and the layout of results/ (result_layout.py)
│   ├── mushroom/rho_sampling/    # Section 4.1
│   ├── cifar10/                  # Sections 4.2, 4.4, Appendix B.2
│   ├── imagewoof/                # Sections 4.3, 4.4, Appendix B.3
│   ├── timing/epoch_time/        # Section 4.4 (Table XI)
│   └── a9a/                      # Appendix B.1
├── results/                      # log.json and config.json of every trial (see "Layout of the results")
├── paper/                        # scripts that regenerate the figures and tables of the paper
│   ├── make_figures.py           # -> paper/figures/  (Figs. 1-3, B-1-B-6, PDF and PNG)
│   ├── make_tables.py            # -> paper/tables/tables.md  (Tables V-XI)
│   ├── text_values.py            # -> paper/tables/text_values.md  (values quoted in the text and in the reply)
│   ├── figures/                  # figures generated from results/ (identical to those in the paper)
│   └── tables/                   # tables generated from results/
├── tools/compare_logs.py         # compares re-run logs with the logs in results/
├── tests/                        # pytest
├── requirements.txt              # environment for the experiments
└── requirements_paper.txt        # minimal environment for regenerating the figures and tables
```

## Layout of the results

Every trial is stored in

```text
results/{dataset}/{condition common to the methods}/{method}/{seed}/{config.json, log.json}
results/{dataset}/{condition common to the methods}/epoch_time/{method}/rep{r}/{config.json, log.json}   # Table XI
```

| Dataset | Condition common to the methods | Example |
|---|---|---|
| `mushroom` | `{sampling}_rho{ρ}` | `random_reshuffle_rho298.4` |
| `a9a` | `{loss}_{sampling}_eta{η}` | `bce_uniform_with_replacement_eta8.543689e-02` |
| `cifar10`, `imagewoof` | `bs{mini-batch size}_lr{learning rate}_lambda{λ}` | `bs128_lr0.001_lambda0.0005` |

The sampling is `random_reshuffle` (random reshuffling) or `uniform_with_replacement` (independent uniform sampling).
The method directory is `{method}_{snapshot}_{inner start}`, where the snapshot is `random`, `final`, or `average`, and the inner start is `reset` or `continue`:

| Method | random | final | average |
|---|---|---|---|
| SVRG | `SVRG_random_reset`, `SVRG_random_continue` | `SVRG_final` | `SVRG_average_reset`, `SVRG_average_continue` |
| NFG-SVRG | `NFG-SVRG_random_reset`, `NFG-SVRG_random_continue` | `NFG-SVRG_final` | — |
| ASA-SVRG | — | — | `ASA-SVRG_reset`, `ASA-SVRG_continue` |
| SGD | `SGD` | | |

With the final snapshot, reset and continue perform the same computation, so the inner start is omitted. The number of epochs differs among the methods (it is set so that $\#\mathrm{grad}/N$ reaches the budget) and is recorded in `config.json`.
The rules are implemented in [`experiments/common/result_layout.py`](experiments/common/result_layout.py), and every `train.py` writes to this layout.

## Correspondence between the paper and this repository

| Paper | Results | Programs |
|---|---|---|
| Fig. 1, Tables V, VI, VII | `results/mushroom/*` (ten configurations and SGD; seven $\rho$ with random reshuffling, three $\rho$ with uniform sampling) | `experiments/mushroom/rho_sampling` |
| Values in the text and in the reply to the reviewers | `results/*` | `paper/text_values.py`, `paper/mushroom_gradient_variance.py`, `paper/a9a_uniform_floor.py` (see below) |
| Fig. 2, Table VIII | `results/cifar10/bs128_lr0.001_lambda0.0005/*` | `experiments/cifar10/reset_continue_bs128` (SVRG/NFG-SVRG random, ASA-SVRG), `snapshot_factorial_bs128` (SVRG/NFG-SVRG final, SVRG average reset), `svrg_average_continue_bs128` (SVRG average continue), `batch_sizes` (SGD) |
| Fig. 3 | `results/imagewoof/bs128_lr0.001_lambda0.0005/{SGD,SVRG_final,NFG-SVRG_final,ASA-SVRG_reset,ASA-SVRG_continue}` | `experiments/imagewoof/walltime_bs128` (the five methods run alternately, one round per seed) |
| Tables IX, X; Figs. B-3, B-4 | `results/cifar10/bs{32,128,512}_lr0.001_lambda0.0005/{SGD,SVRG_final,NFG-SVRG_final,ASA-SVRG_reset,ASA-SVRG_continue}` | `experiments/cifar10/batch_sizes` (SGD, ASA-SVRG continue at 32 and 512), `final_snapshot_bs32_512`, `asa_reset_bs32_512`, and the mini-batch-128 programs above |
| Tables IX, X; Figs. B-5, B-6 | `results/imagewoof/bs{32,128,512}_lr0.001_lambda0.0005/{same five methods}` | `experiments/imagewoof/batch_sizes` (SGD, ASA-SVRG continue), `final_snapshot`, `asa_reset_bs32_512`, `walltime_bs128` |
| Table XI | `results/{cifar10,imagewoof}/bs*/epoch_time/*` (ImageWoof, mini-batch 128: the runs of Fig. 3) | `experiments/timing/epoch_time` |
| Fig. B-1 (MSE loss) | `results/a9a/mse_random_reshuffle_eta1.530030e-01/*` | `experiments/a9a/main`, `experiments/a9a/supplement` (ASA-SVRG continue) |
| Fig. B-2 (BCE loss) | `results/a9a/bce_*/*` | `experiments/a9a/main`, `experiments/a9a/supplement` (SVRG/NFG-SVRG random), `experiments/a9a/bce_uniform` (uniform sampling) |

Each `results/` cell is produced by exactly one program run with its default options, and each trial appears only once.
The experiment that produced a trial is recorded as `experiment` in its `config.json`. For `experiments/mushroom/rho_sampling`, seed 0 is recorded as `ex006_e1_mushroom_rho_sampling` and seeds 1–4 as `ex018_e13_mushroom_per_seed_constants`; both are the computation of the current `train.py`, which derives $L$, $\lambda = \mu$, and $\eta$ from the training data of each seed ($L = 31.44$–$32.89$), so that $\rho$ takes the specified value for every seed. The learning rate of each trial is recorded in its `config.json`.
Some cells are not shown in the paper, for example SVRG and NFG-SVRG with the random snapshot on CIFAR-10 and ImageWoof. The cells `imagewoof/bs512_lr0.001_lambda0.0005/{SVRG,NFG-SVRG}_random_reset` contain only seed 0.
In `cifar10/bs{32,512}` and `imagewoof/bs{32,128,512}`, the `*_random_continue` methods and `ASA-SVRG_continue` (except ImageWoof with mini-batch 128) were run by `batch_sizes/train.py`, whose `config.json` has no `inner_start` field; these runs use continue.

## Setup

The experiments were run with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), and torchvision 0.26.0 on Linux; the experiments with CIFAR-10 and ImageWoof use an NVIDIA GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To regenerate only the figures and tables from `results/`, the GPU environment is not needed:

```bash
pip install -r requirements_paper.txt
```

The datasets are downloaded automatically to `datasets/` on the first run: Mushroom (UCI Machine Learning Repository), a9a (LIBSVM Data), CIFAR-10 (torchvision), and ImageWoof (`imagewoof2-320`, fast.ai).

## Regenerating the figures and tables

```bash
python paper/make_figures.py   # Figs. 1-3, B-1-B-6 -> paper/figures/
python paper/make_tables.py    # Tables V-XI -> paper/tables/tables.md
```

With matplotlib 3.11.2 (`requirements_paper.txt`), the generated figures are pixel-identical to those in the paper; other versions of matplotlib draw the same curves with slightly different tick labels.
The experimental values quoted in the text of the paper and in the reply to the reviewers that are not in Tables V–XI (for example the individual contraction factors $r_c$, the agreement of the numbers of correct test samples in Fig. 1(B), the gradient norms of the collapsed runs of NFG-SVRG, the accuracies at 300 s and 600 s in Fig. 3, and the time per gradient computation) are computed by

```bash
python paper/text_values.py    # -> paper/tables/text_values.md (each value next to the rounded value in the paper)
```

The values for $\sigma^2/K$ and the observed error floors under uniform sampling (Section 4.1 and Appendix B.1) are computed by

```bash
python -I paper/mushroom_gradient_variance.py experiments/mushroom/rho_sampling results/mushroom paper/tables/mushroom_gradient_variance.md
python paper/a9a_uniform_floor.py --output paper/tables/a9a_uniform_floor.md
```

(these two summaries are written in Japanese; `mushroom_gradient_variance.py` uses PyTorch through the data loader of the experiment).

## Running the experiments

Each experiment is run by its `train.py`. By default it runs every condition and seed of the experiment and writes to `results/` (option `--output-root`, available in all programs except the two `batch_sizes` programs). A trial is skipped when its directory already contains a `log.json` with at least the requested number of epochs, so running a program with the default options does not change the stored results. To re-run trials, write them to another directory with `--output-root` and compare them with `tools/compare_logs.py`. Most programs also accept `--methods`, `--seeds`, `--epochs`, and `--workers` (number of parallel processes); see `python experiments/<...>/train.py --help`.

```bash
# Section 4.1: Mushroom (CPU). A short run of one configuration:
python experiments/mushroom/rho_sampling/train.py --methods ASA_SVRG --inner-starts last_iterate \
    --rhos 298.4 --samplings random_reshuffle --seeds 0 --epochs 3 --workers 1 --output-root /tmp/rerun
# -> /tmp/rerun/mushroom/random_reshuffle_rho298.4/ASA-SVRG_continue/0/

# Compare the re-run with the stored results (bitwise by default; use --atol when re-running in a different environment)
python tools/compare_logs.py --new-root /tmp/rerun --reference-root results --atol 1e-12

# Section 4.3: ImageWoof with mini-batch 128 (GPU)
python experiments/imagewoof/walltime_bs128/train.py --output-root /tmp/rerun
```

`experiments/cifar10/batch_sizes/train.py` and `experiments/imagewoof/batch_sizes/train.py` take no options and write to `results/`, skipping the trials that are already there.

### Contents of a trial

- `config.json`: the settings of the trial (method, `inner_start`, learning rate, mini-batch size, number of epochs, $\lambda$, $N_{\mathrm{train}}$, $f(\mathbf w^*)$ for the convex problems, the experiment ID, and, for most GPU experiments, the software versions and the execution environment).
- `log.json`: the values at every evaluation point (the initial point and the end of every outer loop), for example `oracle_calls` (number of stochastic-gradient computations), `objective_gap` or `train_loss`, `accuracy` or `test_accuracy`, `approx_error` ($\|\mathbf e_s\|^2$), and, for the timing experiments, `elapsed_time` and `time_*` in seconds.

The horizontal axis $\#\mathrm{grad}/N$ of the figures is computed from `oracle_calls` by [`paper/grad_count.py`](paper/grad_count.py), which counts the full gradient at a snapshot in the outer loop in which it is used (Section 4).

## Reproducibility

- All programs fix the random seeds with `set_seed` in [`experiments/common/machine_learning_utils.py`](experiments/common/machine_learning_utils.py), which also enables deterministic algorithms (`torch.use_deterministic_algorithms`, `cudnn.deterministic`). On the same hardware and software, a re-run reproduces the stored logs bitwise.
- In a different environment (hardware, GPU model, or library versions), the floating-point results are not bitwise identical. In the convex experiments (Mushroom, a9a), the differences stay at the level of rounding errors and the integer quantities (`oracle_calls`, numbers of correct predictions) are usually identical; use `tools/compare_logs.py --atol` to compare such re-runs. In the neural-network experiments, small differences after the first parameter updates make the trajectories differ slightly, as between random seeds.
- The wall-clock times (Fig. 3, Table XI) depend on the hardware.

## Tests

```bash
pytest tests
```

The tests check that `paper/make_tables.py` and `paper/text_values.py` regenerate `paper/tables/tables.md` and `paper/tables/text_values.md` from `results/`, that `paper/make_figures.py` draws the nine figures, and that short re-runs of the Mushroom experiment (seeds 0 and 1) agree with the stored results.

## Notes

- The comments and docstrings in the programs are written in Japanese. The top of each `train.py` shows the commands to run it.
- Model weights saved during training (`best_model.pth`) are not included.
