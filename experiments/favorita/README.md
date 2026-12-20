# Favorita category-level sales

## GVAR prediction benchmark

Build the private archive with `python -m experiments.favorita.gvar_bundle` from the project root.
The builder extracts standardized sales and split indices from the fixed five-seed input data.
If needed, it first prepares those inputs from the base and cMLP archives described below.
Copy `results/_bundles/favorita/favorita_gvar_remote.zip` to the remote working directory.
With Python 3.10+, PyTorch, NumPy, pandas, SciPy and tmux available, run:

```bash
python -m zipfile -e favorita_gvar_remote.zip favorita_gvar_remote
cd favorita_gvar_remote
PYTHON="$(command -v python)" bash run_tmux.sh --devices cuda:0 cuda:2
```

Specify the available GPUs, or use `--devices cuda:0` for one GPU. The tmux session is
`favorita-gvar`. Detach with Ctrl+B followed by D. Reconnect with `tmux attach -t favorita-gvar`.
For a short CPU check, run `python -m experiments.favorita.gvar --mode smoke --devices cpu`.
Run the full command again after interruption to reuse completed fits. Interrupted fits restart.

The forward GVAR model predicts 12 categories from seven lags using two ReLU hidden layers
of 50 units per lag. Adam takes one full-batch step per epoch for 3,000 epochs (228 examples).
With seed 42, the search crosses learning rates [0.0001, 0.001], coefficient penalties
[0, 0.01, 0.1, 1, 3] and smoothness weights [0, 0.01, 0.025]. The lag-wise L1 and L2
norms have equal weights. The unsquared L2 smoothness penalty compares coefficients
only on consecutive training dates. Validation MSE on 61 dates determines the setting
and checkpoint. Validation runs at epoch 1, every 20 epochs through 200, and every 100 thereafter.
Ties favor earlier checkpoints, then the lower candidate index.

The selected setting is fitted with seeds 43–47. Each run restores its own best validation
checkpoint before forecasting 107 test dates. The benchmark reports predictive performance
only. The summary gives mean test MSE and population standard deviation (ddof = 0).

Results appear under `results/favorita/gvar/full_<ID>/` with a matching ZIP alongside it.
Inspect `search_*.log` and `evaluation_*.log` for progress. The ZIP includes
`validation_candidates.csv`, `selection.json`, `per_seed_metrics.csv`, `target_metrics.csv`,
`summary.csv`, fitted weights, validation histories and test predictions. Keep both ZIPs private.

## Data and model selection

Place the official Store Sales files `train.csv` and `stores.csv` in `data/favorita/raw/`. The smallest eligible store ID is 1 (Quito). Each of the 12 categories must have complete observations on the training dates, positive variance and positive sales on at least 80% of those dates.

Training covers July 2016 through February 2017, validation covers March and April 2017, and testing runs from May 1 through August 15, 2017. Seven-day input windows crossing the missing date of December 25, 2016 are excluded. Training weekday means and residual standard deviations are used to standardize log1p sales across all splits.

Run `python -m experiments.favorita.run --device cuda:0` from the repository root. Use --method to select GSE-VAR, cMLP or Linear-SGL. The seed-42 search evaluates 30 GSE-VAR settings (ten expected-L0 scales and three learning-rate pairs) for up to 3,000 epochs and ten linear-SGL settings. For GSE-VAR, minimum validation MSE determines the checkpoint and setting, with ties broken by epoch and candidate. The selected checkpoint is evaluated directly on the test set.

For a standalone cMLP search from the raw data, run `python -m experiments.favorita.cmlp --device cuda:0`. Use --check-data for input validation or --smoke --device cpu for a short check.

## Remote workflows

Each ZIP contains a separate launcher and frozen inputs. The cMLP builder reads results/favorita/cmlp/full_756d4410363d9050.zip for its inputs. The five-seed builder reads results/favorita/base/11_Favorita.zip and the completed search in results/favorita/cmlp/full_03557bfa19021050.zip. These archives are local files. Keep bundles containing sales data private.

## Favorita cMLP validation search

Run every combination of ten hierarchical group-lasso strengths and two learning rates for 10,000 epochs using seed 42. This is 20 fits. Each combination starts from its seed-42 initialization. Training uses all 228 training samples per update, one hidden layer with 100 units, and ridge regularization 0.01.

The regularization strengths are `[0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1, 10]`; learning rates are `[0.01, 0.003]`. All combinations run to the same maximum epoch. Select the combination and checkpoint with the lowest validation MSE, breaking ties by epoch and candidate index. Compute test predictions only after selection.

The bundle contains the publication's frozen data and preprocessing. There are 61 validation samples and 107 test samples. It starts cMLP only. Five-seed evaluation is performed separately after the selected configuration and training duration have been determined.

### Create the ZIP

From the local repository root:

```bash
python -m experiments.favorita.cmlp_bundle
```

This creates `results/_bundles/favorita/favorita_cmlp_remote.zip`. The publication archive is required when building the ZIP. Remote execution uses the included compact inputs.

### Remote execution

Upload `favorita_cmlp_remote.zip` to `~/GSE-VAR/`, then run:

```bash
cd ~/GSE-VAR
.venv/bin/python -m zipfile -e favorita_cmlp_remote.zip favorita_cmlp_remote
cd favorita_cmlp_remote
PYTHON="$PWD/../.venv/bin/python" bash run_tmux.sh --devices cuda:0 cuda:2
```

The selected physical GPUs are isolated with `CUDA_VISIBLE_DEVICES`, with one worker per GPU. Each worker sees its assigned GPU as `cuda:0`. With two GPUs, each runs ten of the twenty candidates. Each candidate is trained once. Final selection and test evaluation occur after all workers complete. Both `--device` and `--devices` accept a list. For a single GPU, use `--devices cuda:0`.

The launcher preserves the specified Python interpreter and checks dependencies, GPU execution, and input checksums before starting tmux. It does not install or upgrade packages. NumPy, SciPy, pandas, and PyTorch are required.

Detach with Ctrl+B, then D. Reconnect with:

```bash
tmux attach -t favorita-cmlp-10000
```

An existing session is reattached. A second session can use a different `GSE_TMUX_SESSION` value. Reissuing the same evaluation command resumes saved candidate checkpoints. The 10,000-epoch setting has a different result identifier from the earlier 5,000-epoch search.

### Results

Results are written to `results/favorita/cmlp/full_<identifier>`, with a compact ZIP alongside the directory.

- `validation_candidates.csv` reports each combination's best validation MSE, epoch, edge count, and route count.
- `candidates/NN/history.csv` reports training MSE and validation MSE through 10,000 epochs.
- `candidates/NN/checkpoint.npz` stores the last and best weights for resuming.
- `worker_assignment.json` lists the candidate indices assigned to each physical GPU; `worker_0.log`, `worker_1.log`, etc. contain their training logs.
- `selection.json` identifies the selected configuration and epoch.
- `evaluation_metrics.csv` contains the selected model's test MSE and nonself edge count.
- `full_<identifier>.zip` contains evaluation arrays, settings, data, and all candidate histories for return to the local project.

The graph edge count excludes self-edges and counts a target-source pair once regardless of the number of selected lags.

For a short pipeline check, add `--smoke --device cpu`. Smoke outputs have their own identifier and use three epochs, smaller networks, and two candidates.

## Favorita fixed-setting evaluation over five seeds

Hyperparameters are fixed to the completed validation selections: expected-L0 scale 2 for GSE-VAR, and hierarchical group lasso 0.1 with learning rate 0.01 for cMLP.

This experiment measures training randomness at the published configuration on the same held-out sales period. It runs GSE-VAR and cMLP with seeds 43, 44, 45, 46, and 47. The published tuning seed 42 is excluded. It performs ten fits and reuses the published deterministic Linear-SGL evaluation.

Each seed is trained to the method's maximum epoch, and its checkpoint with minimum validation MSE is restored before test evaluation. Validation occurs at epoch 1, every 20 epochs through epoch 200, every 100 epochs thereafter, and the final epoch. Ties retain the earlier checkpoint. Hyperparameters are fixed across all five seeds. Training uses the original training period. For GSE-VAR, the seed controls parameter initialization and DisARM sampling.

| Setting | GSE-VAR | cMLP |
|---|---|---|
| Lag order | 7 | 7 |
| Hidden layers | 1 | 1 |
| Hidden units | 8 | 100 |
| Maximum epochs | 3000 | 10000 |
| Checkpoint selection | Minimum validation MSE for each seed | Minimum validation MSE for each seed |
| Learning rate | 0.003 | 0.01 |
| Gate learning rate | 0.03 | — |
| Regularization | Expected L0 scale 2, divided by 7 × 12² | Hierarchical group lasso 0.1 |
| Other penalties | Smoothness 0.01, weight decay 0.001 | Ridge 0.01 |
| Batch | All training samples | All training samples |

The bundled input arrays are copied from the publication archives. Training weekday means, standardization, missing-date handling, and calendar splits are preserved. There are 228 training, 61 validation, and 107 test samples across 12 categories. The linear reference is checked against the same test dates and observed values. Its original predictions and gate matrix are included.

### Create the remote ZIP locally

From the repository root, run:

```sh
python -m experiments.favorita.seed_bundle
```

This creates `results/_bundles/favorita/favorita_seeds_remote.zip`. The source GSE-VAR publication archive and completed 10,000-epoch cMLP search archive under `results/favorita/base/` and `results/favorita/cmlp/` are needed only when creating the ZIP. Use `--cmlp-results /path/to/search.zip` if the cMLP result ZIP is stored elsewhere. The remote bundle includes the compact frozen inputs.

### Run remotely in tmux

Upload `favorita_seeds_remote.zip` to `~/GSE-VAR/`. From that directory, use the existing virtual environment:

```bash
cd ~/GSE-VAR
.venv/bin/python -m zipfile -e favorita_seeds_remote.zip favorita_seeds_remote
cd favorita_seeds_remote
PYTHON="$PWD/../.venv/bin/python" bash run_tmux.sh --devices cuda:0 cuda:2
```

To use one GPU, replace the last command with:

```bash
PYTHON="$PWD/../.venv/bin/python" bash run_tmux.sh --devices cuda:0
```

The launcher checks the selected Python, dependencies, input checksums, and selected GPUs before creating the session. It does not install or upgrade packages. The required Python packages are NumPy, SciPy, pandas, and PyTorch. Each worker sees only its assigned physical GPU and uses its local `cuda:0`. There is one worker per selected GPU. Tasks are partitioned by worker and run sequentially within each worker.

Detach with Ctrl+B, then D. Reconnect with:

```bash
tmux attach -t favorita-seeds-validation
```

If that session already exists, the launcher reconnects to it. To start another session after inspecting an existing one, choose another name:

```bash
GSE_TMUX_SESSION=favorita-seeds-2 PYTHON="$PWD/../.venv/bin/python" bash run_tmux.sh --devices cuda:0
```

Reissuing the same evaluation command reuses completed, checksum-verified seeds. A seed interrupted during training restarts from its initialization. Completed seeds are preserved. Output directories are identified by configuration, source, frozen data, and software versions.

### Outputs

Results are written to `results/favorita/seeds/full_<identifier>/` within the extracted folder and packaged as the adjacent `full_<identifier>.zip` after all ten fits complete.

- `summary.csv` reports test MSE and Mean Edge Count as mean and population standard deviation over five seeds.
- `per_seed_metrics.csv` contains each seed's MSE, standardized RMSE, selected epoch, validation MSE, selected edge count, and selected route count.
- `target_metrics.csv` contains test MSE by category and seed.
- `jobs/<method>/seed_<seed>/evaluation.npz` contains validation-best weights, validation and test predictions, observed values, graph, lag support, and category-level MSE.
- Each job's `best_model.npz` saves the validation-best checkpoint, and `validation_history.csv` records validation MSE throughout training.
- `worker_*.log` and each job's `progress.json` or `history.json` record progress.
- `manifest.json`, `source_snapshot.json`, and `input_metadata.json` identify the settings, software, source code, and data. `worker_assignment.json` records physical GPUs and their assigned tasks.

Edge counts exclude self-edges and count each target-source pair once if any lag is selected. Lag-specific routes are reported separately. Standard deviations use `ddof=0`. The deterministic linear reference is labeled separately with one evaluation and no estimated standard deviation.

The reported dispersion measures training randomness conditional on this store, data split, and selected configuration. It does not measure uncertainty across stores or sampling periods. Comparisons use all five seeds without selecting the best test result.

For a short pipeline check, add `--mode smoke --devices cpu`. Smoke outputs have a separate identifier and use two epochs, smaller networks, and two seeds.
