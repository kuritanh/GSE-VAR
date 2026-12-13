"""Linear VARX with source-wise sparse-group lasso and an unpenalized intercept."""
import numpy as np


def groups(order, p, layout):
    endogenous = [np.arange(j, order*p, p) for j in range(p)]
    external = [order*p + np.asarray(group) for group in layout.groups]
    return endogenous + external


def fit(endog, exog, observed, layout, group, l1, tolerance=1e-7, max_iterations=100000):
    n, k, p = endog.shape
    design = np.column_stack([endog.reshape(n, -1), exog[:, 0]]).astype(float)
    observed = observed.astype(float)
    mx, my = design.mean(0), observed.mean(0)
    x, y = design-mx, observed-my
    gram, cross = x.T@x/n, x.T@y/n
    step = p / max(2*np.linalg.eigvalsh(gram)[-1], 1e-12)
    blocks = groups(k, p, layout)

    def prox(value):
        out = np.sign(value)*np.maximum(np.abs(value)-step*l1, 0)
        for indices in blocks:
            block = out[indices]
            norm = np.linalg.norm(block, axis=0, keepdims=True)
            out[indices] = block*np.maximum(1-step*group/np.maximum(norm, 1e-300), 0)
        return out

    weights = np.zeros_like(cross)
    extrapolated, momentum = weights.copy(), 1.
    for iteration in range(1, max_iterations+1):
        previous = weights
        weights = prox(extrapolated-step*2*(gram@extrapolated-cross)/p)
        next_momentum = (1+np.sqrt(1+4*momentum**2))/2
        extrapolated = weights+(momentum-1)/next_momentum*(weights-previous)
        momentum = next_momentum
        if iteration % 10 == 0:
            fixed = prox(weights-step*2*(gram@weights-cross)/p)
            residual = float(np.linalg.norm(weights-fixed)/step/max(1., np.linalg.norm(weights)))
            if residual < tolerance:
                return dict(beta=weights, intercept=my-mx@weights,
                            iterations=np.array(iteration), residual=np.array(residual))
    raise RuntimeError(f'Linear VARX did not converge: residual={residual:g}')


def evaluate(fitted, endog, exog):
    n, k, p = endog.shape
    beta = fitted['beta']
    yc = beta[:k*p].reshape(k, p, p).transpose(0, 2, 1)
    xc = beta[k*p:].T[None, :, :]
    design = np.column_stack([endog.reshape(n, -1), exog[:, 0]])
    return dict(predictions=design@beta+fitted['intercept'],
                endogenous_coefficients=np.broadcast_to(yc, (n,)+yc.shape).copy(),
                exogenous_coefficients=np.broadcast_to(xc, (n,)+xc.shape).copy(),
                endogenous_gate=(yc != 0).astype(np.int8),
                exogenous_gate=(xc != 0).astype(np.int8))
