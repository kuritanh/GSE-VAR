# Reproducible experiments

The proposed GSE-VAR uses Bernoulli structural gates, expected L0 regularization and DisARM. Shared fitting, metrics, persistence and reference baselines have one implementation.

Install the project from the repository root:

```bash
python -m pip install -e ".[experiments]"
```

| Experiment | Entry point | Notebook or guide | Evaluation |
|---|---|---|---|
| Lorenz96 | `python -m experiments.lorenz96.run --mode full --device cuda:0` | `lorenz96/experiment.ipynb` | PR/ROC regularization paths and F1 at the pilot-selected setting |
| Favorita | `python -m experiments.favorita.run --device cuda:0` | `favorita/experiment.ipynb` | Minimum validation MSE; held-out MSE, MAE and selected routes |
| Lotka–Volterra | `python -m experiments.lotka_volterra.run --devices cuda:0 cuda:1` | `lotka_volterra/experiment.ipynb` | Verified publication data; independent pilot selection; 20 main fits across three methods; reusable completed pilot/main results |
| Favorita five-seed evaluation | `python -m experiments.favorita.seeds --devices cuda:0` | [Frozen inputs](favorita/README.md) | Fixed settings, seeds 43–47 |
| Favorita VARX | `python -m experiments.favorita_varx.run --devices cuda:0` | [Protocol](favorita_varx/README.md) | Additional sales experiment |

Outputs follow the experiment directory names under results/. Favorita uses base/ for model selection, cmlp/ for the standalone search and seeds/ for repeated evaluation. Portable input bundles go to results/_bundles/ by experiment.

Lorenz96 supports `--mode smoke --device cpu` for pipeline verification with small data and few epochs. Smoke results are separate from full results. Notebooks require `TRAIN=True` to start fitting.

## Remote sessions

Run long remote experiments inside tmux. Activate the intended virtual environment and change to the repository root before starting the session. For example, Lorenz96 on an available GPU0:

```bash
tmux new-session -s lorenz96 -c "$PWD" "'$(command -v python)' -u -m experiments.lorenz96.run --mode full --device cuda:0; exec bash"
```

The absolute Python path preserves the selected virtual environment. Detach with `Ctrl+B`, then `D`; reconnect with `tmux attach -t lorenz96`. The experiment entry points and notebooks do not start tmux automatically. Select only GPUs available for the experiment. The Lotka–Volterra README provides its multi-GPU tmux command.

## Structure

- `shared.py`: numerical metrics, model fitting, checkpoint arrays and run manifests.
- `synthetic.py`: Lorenz96 simulation, independent pilot selection and baseline fitting.
- `lorenz96/`: the Lorenz96 protocol and its exact ten-candidate grids.
- `favorita/`: calendar alignment, training-only preprocessing and validation selection.
- `lotka_volterra/`: multi-species predator–prey reproduction, a multi-GPU work queue and a portable remote bundle; see its README for baseline reuse and selection protocols.
- `reference/`: fixed upstream source excerpts and licenses for data generation and baseline fitting.
- `analyze.py`: read-only aggregation of completed runs.
- `paper_figures.py`: figure generation from the saved publication archives.

## Results and reproducibility

Runs save their full configuration, source snapshot, environment, generation/training seeds, training histories, checkpoint weights and evaluation arrays. Coefficient axes are `[sample, lag_oldest_first, target, source]`. An edge is selected if any lag gate is one; self-edges are excluded from recovery metrics. Inference uses probability >= 0.5.

In Lorenz96, F1 uses the setting chosen on independent pilot data. AUPRC/AUROC for GSE-VAR and NGC use all regularization candidates with 8 hidden units for GSE-VAR and 100 for NGC. Cached fits are shared between the F1 evaluation and the regularization paths. GVAR uses one pilot-selected setting and both time directions for each evaluation series; its ranking curve uses coefficient scores. Linear VAR uses p-value scores. PR integration is trapezoidal over observed points; average precision is saved separately.

In Lotka–Volterra, all main metrics use one fixed setting per method. GSE-VAR uses gate probabilities for ranking. The `auprc` field contains average precision, matching the author implementation; trapezoidal PR area is saved as `auprc_trapezoid`.

```bash
python -m experiments.analyze results/lorenz96/full_<run_id>
```

Full runs can require substantial GPU time. Each run records the source used to produce it. The legacy paper_figures renderer requires a separate results_lightweight.zip archive.

## Favorita input data

Place the official Store Sales competition's `train.csv` and `stores.csv` under `data/favorita/raw/`. The code checks the raw files, selects a store using training data only, excludes windows crossing missing days and freezes training weekday means/scales for validation and test. Raw data are not distributed with the code. See `favorita/README.md` for the exact publication protocol.
