"""Physical lag and target isolation with packed external features."""
import pytest

torch = pytest.importorskip("torch")

from gse_var import ExogenousFeature, ExogenousLayout, GSEVARX


def make_model():
    # Deliberately interleave sources/lags; lag zero has two inputs.
    layout = ExogenousLayout((
        ExogenousFeature("a", 0), ExogenousFeature("a", 2),
        ExogenousFeature("b", -1, known_ahead=True), ExogenousFeature("b", 0),
    ))
    model = GSEVARX(2, 4, 2, 0, True, 3, exogenous_layout=layout).double()
    with torch.no_grad():
        for parameter in model.exogenous_coeff_net.parameters():
            parameter.fill_(0.2)  # Nonconstant outputs with active ReLUs.
    return model


@pytest.mark.parametrize("feature", [0, 1, 2, 3])
def test_changing_one_lag_cannot_change_coefficients_at_other_lags(feature):
    model = make_model()
    y, x = torch.ones(2, 2, 2, dtype=torch.double), torch.ones(2, 1, 4, dtype=torch.double)
    before = model(y, x)[2]
    changed = x.clone()
    changed[..., feature] += 3
    after = model(y, changed)[2]
    lag = model.exogenous_layout.features[feature].lag
    same = [i for i, f in enumerate(model.exogenous_layout.features) if f.lag == lag]
    other = [i for i, f in enumerate(model.exogenous_layout.features) if f.lag != lag]
    torch.testing.assert_close(after[..., other], before[..., other], rtol=0, atol=0)
    assert torch.all(after[..., same] > before[..., same])


def test_parameter_update_is_isolated_to_one_target_and_lag():
    model = make_model()
    y, x = torch.ones(2, 2, 2, dtype=torch.double), torch.ones(2, 1, 4, dtype=torch.double)
    before = model(y, x)[2]
    net = model.exogenous_coeff_net
    with torch.no_grad():
        net.lag_networks[net.lags.index(0)].weights[0][0, 0].add_(0.5)
    after = model(y, x)[2]
    torch.testing.assert_close(after[:, :, 1], before[:, :, 1], rtol=0, atol=0)
    torch.testing.assert_close(after[:, :, 0, [1, 2]], before[:, :, 0, [1, 2]], rtol=0, atol=0)
    assert torch.all(after[:, :, 0, [0, 3]] > before[:, :, 0, [0, 3]])


def test_closed_gate_removes_both_paths_and_jacobian_matches_autograd():
    model = make_model()
    with torch.no_grad():
        model.exogenous_gate[0, 0, 0] = 0
    y = torch.ones(2, 2, 2, dtype=torch.double)
    x = torch.ones(2, 1, 4, dtype=torch.double, requires_grad=True)
    prediction, _, coefficients, _, jacobian, _, _ = model.forward_with_jacobians(y, x)
    direct = torch.stack([
        torch.autograd.grad(model(y, x)[0][:, i].sum(), x)[0]
        for i in range(2)
    ], dim=2)
    torch.testing.assert_close(jacobian, direct)
    assert torch.count_nonzero(jacobian[:, :, 0, 0]) == 0
    altered = x.detach().clone()
    altered[..., 0] += 10
    new_prediction, _, new_coefficients = model(y, altered)
    torch.testing.assert_close(new_coefficients[:, :, 0], coefficients[:, :, 0], rtol=0, atol=0)
    torch.testing.assert_close(new_prediction[:, 0], prediction[:, 0], rtol=0, atol=0)
    assert torch.all(new_prediction[:, 1] > prediction[:, 1])


def test_packed_checkpoint_roundtrip_and_reset():
    model = make_model()
    restored = make_model()
    restored.load_state_dict(model.state_dict())
    y, x = torch.ones(2, 2, 2, dtype=torch.double), torch.ones(2, 1, 4, dtype=torch.double)
    torch.testing.assert_close(restored(y, x)[0], model(y, x)[0])
    restored.reset_parameters()
    assert torch.count_nonzero(restored(y, x)[2]) == 0


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_permuted_packed_features_match_uniform_lag_model(depth):
    """Compare two public model representations with non-symmetric weights."""
    torch.manual_seed(519)
    physical_lags = (2, 1, 0)
    sources = ("a", "b", "c")
    feature_order = (7, 0, 4, 8, 2, 6, 1, 5, 3)
    features = [ExogenousFeature(source, lag)
                for lag in physical_lags for source in sources]
    layout = ExogenousLayout(tuple(features[j] for j in feature_order))
    uniform = GSEVARX(2, 3, 2, 2, True, 4, num_hidden_layers=depth).double()
    packed = GSEVARX(2, 9, 2, 0, True, 4, num_hidden_layers=depth,
                     exogenous_layout=layout).double()
    with torch.no_grad():
        for parameter in uniform.parameters():
            parameter.normal_(std=0.3)
        uniform.exogenous_gate.copy_(torch.randint(0, 2, (3, 2, 3)))
        packed.endogenous_coeff_net.load_state_dict(uniform.endogenous_coeff_net.state_dict())
        packed.endogenous_gate.copy_(uniform.endogenous_gate)
        packed.intercept.copy_(uniform.intercept)
        for index, lag in enumerate(physical_lags):
            group = [j for j, feature in enumerate(layout.features) if feature.lag == lag]
            source_order = torch.tensor([sources.index(layout.features[j].source) for j in group])
            network = packed.exogenous_coeff_net.lag_networks[index]
            for layer, (weight, bias) in enumerate(zip(network.weights, network.biases)):
                source_weight = uniform.exogenous_coeff_net.weights[layer][index]
                source_bias = uniform.exogenous_coeff_net.biases[layer][index]
                if layer == 0:
                    source_weight = source_weight.index_select(-1, source_order)
                if layer == len(network.weights) - 1:
                    source_weight = source_weight.index_select(-2, source_order)
                    source_bias = source_bias.index_select(-1, source_order)
                weight[0].copy_(source_weight)
                bias[0].copy_(source_bias)
        for j, feature in enumerate(layout.features):
            packed.exogenous_gate[0, :, j].copy_(uniform.exogenous_gate[
                physical_lags.index(feature.lag), :, sources.index(feature.source)])

    y = torch.randn(4, 2, 2, dtype=torch.double)
    x = torch.randn(4, 3, 3, dtype=torch.double)
    packed_x = x.flatten(1)[:, feature_order].unsqueeze(1)
    expected = uniform.forward_with_jacobians(y, x)
    actual = packed.forward_with_jacobians(y, packed_x)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-12, atol=1e-12)
    for component in (2, 4, 6):  # coefficients, Jacobians, and J-C
        by_feature = torch.stack([
            expected[component][:, physical_lags.index(f.lag), :, sources.index(f.source)]
            for f in layout.features
        ], dim=-1).unsqueeze(1)
        torch.testing.assert_close(actual[component], by_feature, rtol=1e-12, atol=1e-12)
    differentiable_x = packed_x.clone().requires_grad_(True)
    prediction = packed(y, differentiable_x)[0]
    direct_jacobian = torch.stack([
        torch.autograd.grad(prediction[:, i].sum(), differentiable_x, retain_graph=True)[0]
        for i in range(2)
    ], dim=2)
    torch.testing.assert_close(actual[4], direct_jacobian, rtol=1e-12, atol=1e-12)


def test_prediction_has_no_mixed_derivatives_between_physical_lags():
    model = make_model()
    y = torch.ones(1, 2, 2, dtype=torch.double)
    x = torch.ones(4, dtype=torch.double)
    hessian = torch.autograd.functional.hessian(
        lambda values: model(y, values.reshape(1, 1, 4))[0][0, 0], x,
    )
    for row, first in enumerate(model.exogenous_layout.features):
        for column, second in enumerate(model.exogenous_layout.features):
            if first.lag != second.lag:
                assert hessian[row, column] == 0
    assert hessian[0, 3] > 0  # Same-lag variable interactions remain possible.
    assert hessian[2, 2] > 0  # The known-ahead input is actually used.


def test_packed_disarm_gradient_matches_exact_gate_enumeration():
    from itertools import product
    from gse_var import GSEVARXTrainingConfig
    from gse_var.disarm import _disarm_gradient
    from gse_var.varx import _masked_losses

    torch.manual_seed(72)
    layout = ExogenousLayout((ExogenousFeature("past", 2),
                              ExogenousFeature("future", -1, known_ahead=True)))
    model = GSEVARX(1, 2, 1, 0, True, 2, exogenous_layout=layout).double()
    with torch.no_grad():
        for parameter in model.exogenous_coeff_net.parameters():
            parameter.uniform_(0.1, 0.4)
        model.exogenous_gate_logits.copy_(torch.logit(torch.tensor([[[0.2, 0.65]]])))
    config = GSEVARXTrainingConfig(1, 2, lambda_smooth_exog=0.13,
                                  lambda_jacobian_exog=0.07, verbose=0)
    y, x = torch.rand(3, 1, 1, dtype=torch.double), torch.rand(3, 1, 2, dtype=torch.double)
    targets, times = torch.randn(3, 1, dtype=torch.double), torch.arange(3)
    logits = model.exogenous_gate_logits
    probabilities = logits.sigmoid().flatten()

    def evaluate(bits):
        masks = {"endogenous": torch.ones_like(model.endogenous_gate),
                 "exogenous": torch.as_tensor(bits, dtype=torch.double).reshape(1, 1, 2)}
        return _masked_losses(model, y, x, targets, times, masks, config)

    expectation = logits.new_zeros(())
    for bits in product((0., 1.), repeat=2):
        losses, _ = evaluate(bits)
        mass = torch.prod(torch.stack([p if b else 1 - p
                                      for b, p in zip(bits, probabilities)]))
        expectation = expectation + mass * sum(losses.values())
    exact = torch.autograd.grad(expectation, logits)[0]

    intervals = []
    for p in probabilities.detach().tolist():
        boundaries = sorted({0., p, 1 - p, 1.})
        intervals.append([((left + right) / 2, right - left)
                          for left, right in zip(boundaries, boundaries[1:])])
    estimated = torch.zeros_like(logits)
    for cells in product(*intervals):
        u = logits.new_tensor([cell[0] for cell in cells]).reshape_as(logits)
        first = u < logits.sigmoid()
        second = 1 - u < logits.sigmoid()
        _, first_score = evaluate(first)
        _, second_score = evaluate(second)
        estimated += cells[0][1] * cells[1][1] * _disarm_gradient(
            logits, first, second, first_score, second_score,
        )
    assert torch.count_nonzero(exact) == 2
    torch.testing.assert_close(estimated, exact, rtol=1e-10, atol=1e-10)
