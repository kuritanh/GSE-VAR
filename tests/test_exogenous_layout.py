from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gse_var import (
    ExogenousFeature, ExogenousLayout, GSEVARX, GSEVARXTrainingConfig,
    construct_varx_lagged_dataset, fit_gse_varx, evaluate_coefficients,
    causal_gate_matrices,
)



def layout():
    return ExogenousLayout((ExogenousFeature("promo", 0), ExogenousFeature("promo", 2),
                            ExogenousFeature("oil", 1), ExogenousFeature("payday", -2, known_ahead=True),
                            ExogenousFeature("payday", 0), ExogenousFeature("holiday", 0)))


def model():
    return GSEVARX(num_endogenous=2, num_exogenous=6, order=2, exog_order=0,
                   include_current_exog=True, hidden_layer_size=3, exogenous_layout=layout())


def test_layout_keeps_identity_mask_and_roundtrip():
    spec = layout()
    np.testing.assert_array_equal(spec.lags, [2, 1, 0, -2])
    assert spec.sources == ("promo", "oil", "payday", "holiday")
    assert spec.mask.sum() == 6
    gate = np.arange(12).reshape(1, 2, 6)
    dense = spec.gate_by_lag(gate)
    assert dense.shape == (4, 2, 4)
    assert np.isnan(dense[0, :, 1]).all()
    np.testing.assert_array_equal(dense[2, :, 0], gate[0, :, 0])
    np.testing.assert_array_equal(dense[0, :, 0], gate[0, :, 1])
    coefficients = np.stack([gate, gate + 10])
    unpacked = spec.coefficients_by_lag(coefficients)
    assert unpacked.shape == (2, 4, 2, 4)
    np.testing.assert_array_equal(unpacked[:, 3, :, 2], coefficients[:, 0, :, 3])


@pytest.mark.parametrize("feature", [("x", True), ("x", 1.5), ("", 0), ("x", -1)])
def test_invalid_identity_is_rejected(feature):
    with pytest.raises(ValueError):
        ExogenousFeature(*feature)


@pytest.mark.parametrize("flag", ["False", "True", 1, None])
def test_negative_lag_requires_explicit_boolean(flag):
    with pytest.raises(ValueError, match="known_ahead"):
        ExogenousFeature("holiday", -1, known_ahead=flag)


def _packed_model(features):
    spec = ExogenousLayout(tuple(ExogenousFeature(*feature) for feature in features))
    return GSEVARX(2, len(features), 1, 0, True, 3, exogenous_layout=spec)


@pytest.mark.parametrize("features", [
    [("b", 1), ("a", 1), ("c", 0)],  # same lag groups, different column order
    [("a", 1), ("c", 0), ("b", 1)],  # different lag groups
    [("a", 2), ("b", 2), ("c", 0)],  # same column order, different physical lag
])
def test_checkpoint_rejects_incompatible_features_before_copying(features):
    source = _packed_model([("a", 1), ("b", 1), ("c", 0)])
    target = _packed_model(features)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    for strict in (True, False):
        with pytest.raises(RuntimeError, match="exogenous"):
            target.load_state_dict(source.state_dict(), strict=strict)
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, before[name])


def test_checkpoint_verifies_packing_indices_and_warns_on_legacy_metadata():
    state = model().state_dict()
    model().load_state_dict(state)
    state.pop("_exogenous_identity")
    with pytest.warns(UserWarning, match="Legacy checkpoint"):
        model().load_state_dict(state)
    name = "exogenous_coeff_net.packed_order"
    state[name] = state[name].flip(0)
    with pytest.raises(RuntimeError, match="lag grouping"):
        model().load_state_dict(state)


def test_one_exogenous_lag_cannot_be_mistaken_for_a_contemporaneous_input():
    y = np.arange(16).reshape(8, 2)
    x = np.arange(8).reshape(8, 1)
    data = construct_varx_lagged_dataset(y, x, order=1, exog_order=1, include_current_exog=False)
    lagged = GSEVARX(2, 1, 1, 1, False, 3)
    current = GSEVARX(2, 1, 1, 0, True, 3)
    np.testing.assert_array_equal(evaluate_coefficients(lagged, data).exogenous_lags, [1])
    with pytest.raises(ValueError, match="exogenous lags"):
        evaluate_coefficients(current, data)
    with pytest.raises(RuntimeError, match="exogenous"):
        current.load_state_dict(lagged.state_dict())


def test_duplicate_and_inconsistent_labels_rejected():
    with pytest.raises(ValueError, match="unique"):
        ExogenousLayout((ExogenousFeature("x"), ExogenousFeature("x")))
    with pytest.raises(ValueError, match="label"):
        ExogenousLayout((ExogenousFeature("x", 0, "A"), ExogenousFeature("x", 1, "B")))


def test_raw_construction_indexes_actual_lags_and_future_only_when_declared():
    y = np.arange(24).reshape(12, 2)
    x = np.column_stack([100 + np.arange(14), 200 + np.arange(14), 300 + np.arange(14)])
    args = dict(order=2, exog_names=["promo", "oil", "payday"],
                exog_lags={"promo": [0, 1, 4], "oil": [1, 5], "payday": [-2, -1, 0, 1, 2]})
    with pytest.raises(ValueError, match="known_ahead"):
        construct_varx_lagged_dataset(y, x, **args)
    ds = construct_varx_lagged_dataset(y, x, **args, known_future_exog=["payday"])
    assert ds.endogenous_predictors.shape == (7, 2, 2)
    assert ds.exogenous_predictors.shape == (7, 1, 10)
    np.testing.assert_array_equal(ds.time_index, np.arange(5, 12))
    for sample, t in enumerate(ds.time_index):
        np.testing.assert_array_equal(ds.endogenous_predictors[sample], y[t-2:t])
        expected = [x[t-f.lag, args["exog_names"].index(f.source)] for f in ds.exogenous_layout.features]
        np.testing.assert_array_equal(ds.exogenous_predictors[sample, 0], expected)
    # No trailing known-ahead rows => trim the final two responses, not pad/leak.
    short = construct_varx_lagged_dataset(y, x[:12], **args, known_future_exog=["payday"])
    assert short.time_index[-1] == 9


def test_expanded_inputs_not_shifted_twice_and_blocks_not_crossed():
    y = [np.ones((6, 2)), np.ones((7, 2)) * 10]
    x = [np.ones((6, 6)) * 2, np.ones((7, 6)) * 20]
    ds = construct_varx_lagged_dataset(y, x, order=2, exog_features=layout())
    assert ds.responses.shape == (9, 2)
    np.testing.assert_array_equal(ds.exogenous_predictors[0, 0], x[0][2])
    np.testing.assert_array_equal(ds.exogenous_predictors[4, 0], x[1][2])
    assert ds.time_index[4] - ds.time_index[3] > 1
    with pytest.raises(ValueError, match="exog_order"):
        construct_varx_lagged_dataset(y, x, order=2, exog_order=1, exog_features=layout())














def test_exact_nonzero_routes_and_aggregated_graph_agree():
    m = model()
    with torch.no_grad():
        m.exogenous_gate.zero_()
        m.exogenous_gate[0, 0, :2] = 0.08
    matrices = causal_gate_matrices(m, branch="exogenous")
    assert np.nansum(matrices.by_lag[:, 0, 0]) == 2
    assert matrices.aggregated[0, 0] == 1
    np.testing.assert_array_equal(m.exogenous_graph_from_gate(), matrices.aggregated)
    past = causal_gate_matrices(m, branch="exogenous", lag_scope="past")
    assert (past.lags > 0).all()
    assert np.isnan(past.aggregated[:, 2:]).all()


@pytest.mark.parametrize("aggregation", ["max", "mean", "median"])
def test_training_separate_selection_costs_shapes_and_jacobian_gate_detachment(aggregation):
    rng = np.random.default_rng(8)
    y, x = rng.normal(size=(12, 2)), rng.normal(size=(12, 6))
    cfg = GSEVARXTrainingConfig(order=2, hidden_layer_size=3, max_epochs=1, batch_size=16,
                                lambda_l0=0.01, lambda_l0_exog=0.02,
                                lambda_jacobian=0.1, strength_aggregation=aggregation,
                                verbose=0, device="cpu")
    result = fit_gse_varx(y, x, cfg, exog_features=layout(), endog_names=["salesA", "salesB"])
    assert result.exogenous_coeffs.shape == (10, 1, 2, 6)
    assert result.exogenous_graph.shape == (2, 4)
    assert result.exogenous_strength.shape == (2, 4)
    assert result.exogenous_graph_by_lag.shape == (4, 2, 4)
    assert result.exogenous_coeffs_by_lag.shape == (10, 4, 2, 4)
    assert result.exogenous_term_graph.shape == (2, 6)
    assert all(np.isfinite(v).all() for v in result.history.values())
    for source, group in enumerate(layout().groups):
        c = torch.from_numpy(np.take(result.exogenous_coeffs[:, 0], group, axis=-1)).permute(0, 2, 1).unsqueeze(-1)
        expected = result.model.coefficient_strength(c, aggregation).numpy().ravel()
        np.testing.assert_allclose(result.exogenous_strength[:, source], expected)
    ds = construct_varx_lagged_dataset(y, x, order=2, exog_features=layout())
    result.model.zero_grad(set_to_none=True)
    mismatches = result.model.coefficient_jacobian_mismatches_for_regularization(
        torch.tensor(ds.endogenous_predictors), torch.tensor(ds.exogenous_predictors))
    sum(v.square().mean() for v in mismatches).backward()
    assert result.model.endogenous_gate.grad is None
    assert result.model.exogenous_gate.grad is None


def test_evaluation_reads_only_predictors_and_restores_model_state():
    m = model()
    y, x = np.ones((5, 2, 2)), np.ones((5, 1, 6))
    ds = construct_varx_lagged_dataset(np.ones((7, 2)), np.ones((7, 6)), order=2, exog_features=layout())
    ds.responses[:] = np.nan  # Deliberately unusable: must never be accessed.
    m.train()
    saved = {k: v.clone() for k, v in m.state_dict().items()}
    evaluation = evaluate_coefficients(m, ds, batch_size=2)
    direct = evaluate_coefficients(m, (y, x), batch_size=5)
    np.testing.assert_allclose(evaluation.exogenous_coeffs, direct.exogenous_coeffs, rtol=1e-5)
    assert m.training
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, saved[k])
    with pytest.raises(ValueError, match="identities"):
        evaluate_coefficients(m, replace(ds, exogenous_layout=None))




def test_raw_api_fit_and_evaluation_layouts_agree():
    y, x = np.ones((10, 2)), np.arange(24).reshape(12, 2).astype(float)
    kwargs = dict(exog_names=["promo", "calendar"], exog_lags={"promo": [0, 3], "calendar": [-2, 0]},
                  known_future_exog=["calendar"])
    cfg = GSEVARXTrainingConfig(order=2, hidden_layer_size=2, max_epochs=1,
                                lambda_l0=0.01, lambda_l0_exog=0.02, verbose=0)
    result = fit_gse_varx(y, x, cfg, **kwargs)
    ds = construct_varx_lagged_dataset(y, x, order=2, **kwargs)
    ev = evaluate_coefficients(result, ds)
    np.testing.assert_allclose(ev.exogenous_coeffs, result.exogenous_coeffs, rtol=1e-5)
    assert result.exogenous_graph.shape == (2, 2)
