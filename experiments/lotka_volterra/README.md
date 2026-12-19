# Multispecies Lotka–Volterra

This experiment compares GSE-VAR, GVAR and linear VAR on the predator–prey system in Section 4.2 and Appendices H.3 and K of the [GVAR paper](https://arxiv.org/abs/2101.07600).

## Running the experiment

Activate a Python environment with CUDA-enabled PyTorch and run the following commands from the project root. The first run downloads the published CSV files from the pinned revision and verifies their SHA-256 hashes. If the data are already available locally, add `--offline` to prevent downloads.

```bash
python -m pip install -e ".[experiments]"
python -m experiments.lotka_volterra.run plan
python -m experiments.lotka_volterra.run --mode smoke --devices cpu cpu
```

The plan lists the settings and candidate counts. The smoke test checks input preparation, search and aggregation. For a full run with two GPUs and local data, start a tmux session.

```bash
tmux new-session -s lotka -c "$PWD" "'$(command -v python)' -u -m experiments.lotka_volterra.run --devices cuda:0 cuda:1 --offline; exec bash"
```

Each GPU runs one worker that takes tasks from a shared queue. Each worker fits linear VAR on the CPU. Device indices follow PyTorch's visible devices. For example, with `CUDA_VISIBLE_DEVICES=2,4`, specify `cuda:0 cuda:1`. For one GPU, use `--devices cuda:0`. Detach with `Ctrl+B` followed by `D` and reconnect with `tmux attach -t lotka`.

## Resuming and reusing completed fits

Full runs write to `results/lotka_volterra/full_<ID>/`. The source code, configuration and software versions determine the run ID. Repeat the command to verify and reuse completed fits. Interrupted fits restart from the beginning. Inspect `failure.json` and resolve the problem before using `--retry-failed`. After a forced shutdown, check that the process recorded in `RUNNING.lock` has stopped on the recorded host before removing a stale lock.

Use `--reuse-from` to copy compatible pilot and evaluation fits, including individual forward or reverse GVAR fits. Use `--reuse-baselines-from` to reuse only GVAR and linear VAR while fitting GSE-VAR again. Workers process the remaining tasks. The runner checks input hashes, software versions, settings, training and evaluation code, and output checksums. It records transfers in `reuse_results.json` or `reuse_baselines.json` and preserves the source results.

The source may be a run directory, a project or a parent directory containing projects. The runner reports the most recently launched compatible run. Specify the run directory to select a particular source. To switch to a new bundle, stop the previous run with `Ctrl+C` in its tmux session and detach. With the virtual environment active, run the following commands on the remote host.

```bash
cd ~/GSE-VAR
python -m zipfile -e lotka_volterra_selected.zip lotka_volterra_selected
cd lotka_volterra_selected
tmux new-session -s lotka-selected -c "$PWD" "'$(command -v python)' -u -m experiments.lotka_volterra.run --devices cuda:0 cuda:1 --offline --reuse-from ..; exec bash"
```

## Portable bundle and notebook

```bash
python -m experiments.lotka_volterra.run bundle --offline
```

The command writes `results/_bundles/lotka_volterra/lotka_volterra_selected.zip` with source code, dependency definitions, verified publication CSVs and generated pilot series. `BUNDLE_MANIFEST.json` contains SHA-256 hashes. The extracted directory serves as the project root.

In [experiment.ipynb](experiment.ipynb), set `TRAIN=True` to start the same runner. Set `DEVICES` and `REUSE_FROM` to select GPUs and a source for completed fits.

## Data and simulation

| Property | Setting |
|---|---|
| Variables | 10 prey and 10 predator species |
| Evaluation data | Five independent series of 2,000 observations each, seeds 42–46 |
| Maximum lag | 1 for all methods |
| Graph | Two parents of the opposite type per species, 40 non-self edges |
| Parameters | α = ρ = 1.1, β = δ = 0.2, η = 2.75 × 10⁻⁵ |
| Integration | Authors' RK4 implementation, step size 0.01, every tenth point from 20,000 steps |
| Populations | Initial values drawn from U(10, 100), additive Gaussian noise with SD 0.1 at each step, negative values clipped to zero |
| Evaluation | Rows represent targets and columns represent sources. Metrics exclude self-edges. |

Evaluation uses the authors' CSVs standardized over each full series. [source_manifest.json](source_manifest.json) records the sources and hashes of all ten files. The authors' generator produces three independent pilot series with seeds 10000–10002. Tests compare the generator with the published data.

## Training and model selection

**GSE-VAR** uses one hidden layer with 32 units, 10,000 epochs, learning rates of 0.003 for coefficient generators and 0.03 for gates, an L2 weight of 0.001 and initial gate probability 0.5. DisARM and Adam support joint training. The search crosses expected L0 scales `[0.003, 0.01, 0.03, 0.1, 0.2]` with smoothness weights `[0.01, 0.1]`, using λ₀ = scale / (K × 20 × 20). Training uses seed 142 for pilot fits and seeds 42–46 for evaluation.

**GVAR** uses two hidden layers of 50 units each, Adam with learning rate 0.0001, 500 epochs and batch size 256. The search crosses λ values `[0, 0.25, 0.5, 0.75, 1]` with γ values `[0, 0.0025, 0.005, 0.0075, 0.01]`. Candidate (i, j) uses seed 42 + i + j across series and time directions. Training preserves the authors' batching and smoothness calculation. Time-reversal graph selection uses 20 quantile levels and the original handling of degenerate graphs.

**Linear VAR** uses the authors' LinVAR implementation with a statsmodels VAR(1), an intercept and F-tests. The Benjamini–Hochberg correction applies to all 400 pairs at FDR 0.05.

For each neural model, the setting with the highest balanced accuracy averaged over signs and pilot series is used on all five evaluation series. Ties are resolved by edge count, hidden layer width and configuration hash, in that order. Linear VAR uses fixed settings.

| Phase | Jobs | GSE-VAR fits | GVAR fits | Linear VAR fits |
|---|---:|---:|---:|---:|
| Pilot search | 105 | 30 | 150 | 0 |
| Evaluation | 15 | 5 | 10 | 5 |

Each GVAR job includes a forward and a reverse fit.

## Metrics and outputs

Sign recovery uses positive and negative balanced accuracy and their mean. Each selected edge receives the sign of its median coefficient over time. Unselected pairs receive zero. Graph metrics include balanced accuracy, F1, AUROC and AUPRC. Following the authors' implementation, `auprc` stores average precision and `auprc_trapezoid` stores trapezoidal area. Ranking uses gate probabilities for GSE-VAR, temporal medians of absolute coefficients for GVAR and negative BH-adjusted p-values for linear VAR.

| Output | Contents |
|---|---|
| `summary.csv` | Means and population standard deviations (ddof = 0) |
| `main_metrics.csv` and `main_all_candidates.csv` | Per-series results for the selected settings |
| `gvar_selected_setting.json` | Pilot selection and evaluation summary for GVAR |
| `paper_table3_comparison.csv` | Differences from Table 3 for GVAR and linear VAR, with selection details |
| `figures/` | PDF and PNG plots of sign accuracy, signed graphs and coefficient trajectories |
| `jobs/<ID>/` | Settings, metrics, predictions, coefficients, gates, probabilities, weights, histories and checkpoints |
| `manifest.json`, `source_snapshot.json` and `inputs.json` | Configuration, source code, environment and input hashes |
| `worker_*.log` and `worker_*_environment.json` | Progress and device information |

To regenerate tables and figures without training, replace the example path with the completed run directory.

```bash
python -m experiments.lotka_volterra.run aggregate --study results/lotka_volterra/full_<ID>
```

## Reference settings

The [pinned GVAR repository](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6) lists a λ range of 0–3 in `bin/run_grid_search.py`. This experiment uses 0–1, consistent with Table 8 and Figure 9 of the paper and the [saved grid](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6/bin/logs/LotkaVolterra/gvar). The independent pilot series determine the settings before evaluation on the [published data](https://github.com/i6092467/GVAR/tree/e06268f87fbe923580af14b2cab26399191747a6/datasets/experiment_data/lotka-volterra).
