# Binary VAR numerical reference

The NPZ and JSON store weights, coefficients, the graph and losses from a deterministic CPU run of the Bernoulli/DisARM trainer at commit `2c3aa7e`. NumPy's `default_rng(751)` generates 24 observations of three variables. With two lags, all 22 training samples fit in one batch. See `test_disarm_regression.py` for the training settings and numerical tolerances.

This reference isolates full-batch behavior from changes to how mini-batches account for adjacent time points. Separate tests check the mini-batch objective and its gradient against the sum over all valid pairs.
