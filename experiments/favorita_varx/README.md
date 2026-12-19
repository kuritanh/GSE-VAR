# Favorita VARX comparison

GSE-VARX and linear VARX with sparse-group lasso use identical inputs and target dates.

## Protocol

- Same store and 12 sales categories as the existing Favorita VAR experiment.
- Train: 2016-07-01–2017-02-28; validation: 2017-03-01–2017-04-30; test: 2017-05-01–2017-08-15.
- Seven sales lags. Preserve the original weekday adjustment, training-only standardization and missing-day exclusions: 228/61/107 prediction targets.
- Twelve category promotion counts at lags **0 and 1**; payday flag (15th or last calendar day) at lags **0, 1 and 2**: **27 external features** from 13 sources.
- Promotion: log1p followed by training-only mean/SD scaling. Payday remains binary. Target-day promotion plans and calendar dates are assumed known when predicting the next day's sales. Lag zero means the target date, not an observed future sales value.
- GSE-VARX: one hidden layer with 8 nodes; physical-lag/target-independent coefficient networks; DisARM; 5,000 epochs; seed 42. The original 10 sparsity scales and 3 learning-rate pairs give **30 fits**. The scale is converted as `lambda_l0 = scale/(7*12*12)` and the same per-route L0 cost is used in both branches. Smoothness 0.01 and weight decay 0.001 are unchanged.
- Linear VARX: fixed coefficients, unpenalized intercept, original L1 cost 0.0001 and **10** group penalties. Grouping is by original source across its included lags, separately for each target. All endogenous/external predictors are subject to sparse-group selection.
- Choose the minimum validation MSE across candidate checkpoints. Check epoch 1, every 20 epochs through 200, every 100 thereafter, and the last epoch. Test only after both searches finish. **40 total fits; no pilot stage, no post-selection refit.**

## Remote execution

Run `python -m experiments.favorita_varx.bundle` locally. Put the resulting `results/_bundles/favorita_varx/favorita_varx_remote.zip` in `~/GSE-VAR`, then:

```bash
cd ~/GSE-VAR
python -m zipfile -e favorita_varx_remote.zip favorita_varx_remote
cd favorita_varx_remote
PYTHON="$PWD/../.venv/bin/python" bash run_tmux.sh --devices cuda:0 cuda:2
```

Use the absolute Python path of your working environment if it differs. The bundle includes source and frozen data; editable installation and package upgrades are unnecessary. Required packages are numpy, torch, scipy and pandas. Environment and selected CUDA devices are checked before the tmux session starts.

`--devices` specifies the GPUs you permit this experiment to use. GSE-VARX candidates are distributed round-robin across those GPUs, with one training worker per GPU. Linear VARX runs separately on CPU. For one GPU, specify only that device. All three GPUs may be specified explicitly. Device numbers follow the current `CUDA_VISIBLE_DEVICES` mapping.

Detach: **Ctrl-b, then d**. Reattach:

```bash
tmux attach -t favorita-varx
```

If that session already exists, attach to it; the launcher does not terminate or overwrite an existing session. Set `GSE_TMUX_SESSION` to use a distinct session name.

CPU smoke check, using the identical data dates but four short candidate fits:

```bash
PYTHON="$PWD/../.venv/bin/python" GSE_TMUX_SESSION=favorita-varx-smoke bash run_tmux.sh --mode smoke --devices cpu
```

Rerun the same command after an interrupted process has exited. Completed candidates are checksum-verified and reused. Neural candidates resume from their last saved checkpoint, including Adam moments and the DisARM generator state; at most the epochs since the last checkpoint are repeated. Resume requires the same PyTorch version and device type. A `RUNNING.lock` records the parent host/PID; remove a stale lock only after verifying that process has ended.

## Outputs

`results/favorita_varx/full_<signature>/` contains:

- `comparison_metrics.csv`: matched test MSE/RMSE and separate endogenous/external selection counts.
- Per method: `selection.json`, `target_metrics.csv`, `lag_routes.csv`, and `evaluation.npz` with test predictions, coefficients, Jacobians, masks, dates and source/lag identities.
- Per candidate: validation history, completed-fit record and resumable neural checkpoint or linear coefficients.
- `manifest.json`, data/source snapshots, worker logs, and `completed.json`. These retain the data fingerprint, search settings and software versions. Old VAR results are not reused as VARX fits.

Return the entire `full_<signature>` result folder, or zip that folder, for local analysis.

## Local reproduction and packaging

```bash
python -m experiments.favorita_varx.run --prepare-only
python -m experiments.favorita_varx.run --check-data
python -m experiments.favorita_varx.run --mode smoke --devices cpu
python -m experiments.favorita_varx.bundle
```

If frozen inputs are absent, preparation uses the original category-level `data/favorita/raw/train.csv` and `stores.csv` (or their official zip), including the `onpromotion` column. Preparation selects the same store using training sales only. No test values are used to fit transformations or choose hyperparameters.
