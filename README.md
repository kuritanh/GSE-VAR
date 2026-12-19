# GSE-VAR

**Gated Self-Explaining Vector Autoregression (GSE-VAR)** is a PyTorch model for nonlinear Granger causality inference and one-step-ahead forecasting. It learns which past observations to use for each target series and expresses each prediction as a sum of contributions from those observations.

Binary gates select source–target pairs at individual lags. The selected paths stay fixed at inference, while their coefficients vary with the observed values. **GSE-VARX** extends the model to external predictors such as planned promotions and calendar events.

[Quick start](#quick-start) · [Interpreting predictions](#interpreting-predictions) · [External predictors](#external-predictors) · [Experiments](#experiments)

## Installation

Use Python 3.10 or later. To install the package with NumPy and PyTorch, clone the repository and run the following commands.

```bash
git clone https://github.com/kuritanh/GSE-VAR.git
cd GSE-VAR
python -m pip install -e .
```

For plotting, install `python -m pip install -e ".[viz]"`. For the full experiment environment, including plotting and notebook dependencies, use `python -m pip install -e ".[experiments]"`.

## Quick start

The example below generates three series. The second series depends on its own previous value and the previous value of the first series. The third series is independent noise.

```python
import numpy as np
from gse_var import GSEVARTrainingConfig, fit_gse_var

rng = np.random.default_rng(42)
data = rng.standard_normal((400, 3)).astype(np.float32)
for t in range(1, len(data)):
    data[t, 1] = 0.5 * data[t - 1, 1] + 0.8 * data[t - 1, 0] + 0.2 * data[t, 1]

config = GSEVARTrainingConfig(
    order=2,
    hidden_layer_size=8,
    max_epochs=100,
    learning_rate=0.003,
    gate_learning_rate=0.03,
    gate_probability_init=0.5,
    lambda_l0=0.01,
    seed=42,
    device="cpu",
    verbose=0,
)
result = fit_gse_var(data[:320], config)
print(result.causal_graph)
print("First series → second series:", result.causal_graph[1, 0])
```

The graph uses **rows for targets and columns for sources**. An entry `[i, j]` is one if the model selects at least one lag of series `j` to predict series `i`. Diagonal entries represent a series' own history.

Pass observations in chronological order as an array of shape `(time, variables)`. For independent sequences, pass a list of arrays. Lag windows and smoothness penalties stay within each sequence. When standardizing data, estimate the transformation on the training period and apply it to later observations.

## Interpreting predictions

Continuing the example, predict the first held-out observation using the last two training observations. For each source, multiply its lagged values by their coefficients and sum over lags.

```python
from gse_var import evaluate_coefficients

history = data[320 - config.order:320][None, :, :]
coeffs = evaluate_coefficients(result, history).coeffs
target = 1
contributions = (coeffs[0, :, target, :] * history[0]).sum(axis=0)
prediction = result.intercept[target] + contributions.sum()

print("Contributions by source:", contributions)
print("Prediction:", prediction)
print("Observed value:", data[320, target])
```

In a CPU run with the seed above, the contributions were approximately `[1.885, -0.139, 0.000]`. Adding the intercept gave a forecast of 1.732 for an observed value of 1.709. The third series contributed zero because the model excluded both of its lags for this target.

| Output | Meaning |
|---|---|
| `result.causal_graph` | Binary graph aggregated over lags, indexed by target and source |
| `result.model.gate_probabilities` | Learned selection probabilities for individual lags, targets and sources |
| `result.coeffs` | Effective training coefficients with axes `(sample, lag, target, source)` |
| `result.intercept` | One intercept per target |

Lags are ordered from oldest to newest. The last lag index corresponds to the immediately preceding observation. Use `evaluate_coefficients` to compute coefficients for new inputs without refitting.

A coefficient gives the weight assigned to an observed value. Its product with that value gives the contribution to the prediction. Because the coefficients themselves depend on the inputs, their signs can differ from those of the local prediction derivatives. Use `evaluate_jacobian_agreement` or `evaluate_varx_jacobian_agreement` to compare the two.

## How the model works

For target $i$ and lag $k$, a binary gate vector $z_{ki}$ masks the inputs to a dedicated coefficient generator $f_{ki}$ and masks its outputs.

```math
c_{ki,t}=z_{ki}\odot f_{ki}(z_{ki}\odot x_{t-k}),\qquad
\widehat{x}_{i,t}=b_i+\sum_{k=1}^{K} c_{ki,t}^{\top}x_{t-k}.
```

Closing a gate removes the corresponding term from the prediction and prevents that input from changing the other coefficients at the same lag. If all gates from a source to a target are closed, the target prediction is independent of that source's history.

Training minimizes the expected prediction error with penalties for temporal changes in coefficients and the expected number of selected paths.

```math
\mathbb{E}_z\!\left[\mathrm{MSE}+\gamma\mathcal{S}(C)\right]
+\lambda_0\sum_{k,i,j}\sigma(\alpha_{kij}).
```

The gate logits $\alpha$ determine independent Bernoulli probabilities. Each update uses two antithetic gate samples. DisARM estimates the gradient for the gate logits, and Adam updates the logits and coefficient generators jointly. At inference, a gate is open if its learned selection probability is at least 0.5.

## External predictors

Use **GSE-VARX** when some variables are available as predictors but do not need forecasts themselves. The two branches have separate gates and sparsity penalties. This example uses a scheduled promotion whose value is known at forecast time.

```python
import numpy as np
from gse_var import GSEVARXTrainingConfig, fit_gse_varx

rng = np.random.default_rng(42)
promotion = rng.binomial(1, 0.2, size=(300, 1)).astype(np.float32)
sales = rng.normal(size=(300, 2)).astype(np.float32)
sales[:, 0] += 2 * promotion[:, 0]

config_x = GSEVARXTrainingConfig(
    order=3,
    exog_order=1,
    include_current_exog=True,
    hidden_layer_size=8,
    max_epochs=50,
    lambda_l0=0.01,
    lambda_l0_exog=0.005,
    early_stopping=True,
    early_stopping_patience=10,
    device="cpu",
    verbose=0,
)
result_x = fit_gse_varx(
    sales[:240], promotion[:240], config_x,
    validation_data=(sales[240:], promotion[240:]),
)
print(result_x.endogenous_graph)
print(result_x.exogenous_graph)
print(result_x.best_epoch, result_x.best_validation_mse)
```

Early stopping restores the state with the lowest validation MSE. When preparing validation windows, include any preceding observations needed as lag context.

For variable-specific lags, pass `exog_names` and `exog_lags` to `fit_gse_varx`. Lag zero refers to the forecast date. Negative lags refer to later dates and require declaring the corresponding variables in `known_future_exog`. Only use values available when the forecast is made.

## Experiments

The [experiment guide](experiments/README.md) lists commands, notebooks and output locations. Run the experiments from the repository root after installing the `experiments` extra.

| Experiment | Research question | Data |
|---|---|---|
| [Lorenz96](experiments/lorenz96/README.md) | How well does the model recover the interaction graph from short nonlinear series? | Simulated locally |
| [Multispecies Lotka–Volterra](experiments/lotka_volterra/README.md) | How well does the model recover both the graph and interaction signs? | Published predator–prey series and independent simulations |
| [Favorita](experiments/favorita/README.md) | Which product categories contribute to daily sales forecasts? | [Store Sales competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) |
| [Favorita VARX](experiments/favorita_varx/README.md) | How do external predictors enter the sales forecasts? | Additional analysis of the same sales data |

To check the Lorenz96 pipeline on a CPU, run the following command.

```bash
python -m experiments.lorenz96.run --mode smoke --device cpu
```

For Favorita, place `train.csv` and `stores.csv` in `data/favorita/raw/`. The repository excludes sales data and saved runs. The remote workflows for the cMLP search and five-seed evaluation require additional result archives described in the [Favorita guide](experiments/favorita/README.md).

## Tests

With the experiment dependencies installed, run the test suite from the repository root.

```bash
python -m pip install pytest
python -m pytest -q
```

## References

- Dong, Mnih, and Tucker (2020). [DisARM: An Antithetic Gradient Estimator for Binary Latent Variables](https://arxiv.org/abs/2006.10680).
- Marcinkevičs and Vogt (2021). [Interpretable Models for Granger Causality Using Self-explaining Neural Networks](https://arxiv.org/abs/2101.07600).
- Tank et al. (2022). [Neural Granger Causality](https://arxiv.org/abs/1802.05842).

See [reference implementations](experiments/reference/README.md) for the source revisions and third-party licenses.
