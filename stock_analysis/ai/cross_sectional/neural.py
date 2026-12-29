"""Small neural net for the pooled model, as an alternative to LightGBM.

`fit_pooled_net` trains a few identical multilayer perceptrons that differ only
in their random start and averages their probabilities: a single small net on a
weak signal gives noticeably different rankings from one seed to the next.

What the net needs that trees do not:

- Missing values are replaced by the training median. For the per-date ranked
  features that is about 0.5, "typical".
- Inputs are standardised with the training mean and standard deviation, and
  clipped to +-`_CLIP`, so a VIX level never seen in training cannot push the net
  far outside the range it was fitted on.

Training runs a fixed number of epochs. scikit-learn's own early stopping holds
out random rows, and with overlapping label windows those are near-copies of
training rows, so it would not notice overfitting.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

# Small and regularised for the same reason the trees are shallow
DEFAULT_MLP_PARAMS: dict = {
    "hidden_layer_sizes": (32, 16),
    "alpha": 0.01,
    "batch_size": 1024,
    "learning_rate_init": 0.001,
    "max_iter": 10,
}
DEFAULT_MEMBERS = 5
_CLIP = 5.0


@dataclass
class PooledNet:
    """Averaged nets with the input scaling they were trained on."""

    members: list[MLPClassifier]
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def _inputs(self, X: np.ndarray) -> np.ndarray:
        filled = np.where(np.isnan(X), self.median, X)
        scaled = (filled - self.mean) / self.std
        return np.clip(scaled, -_CLIP, _CLIP).astype(np.float32)

    def positive_probability(self, X: np.ndarray) -> np.ndarray:
        inputs = self._inputs(X)
        return np.mean([net.predict_proba(inputs)[:, 1] for net in self.members], axis=0)

    def permutation_effect(self, X: np.ndarray, seed: int) -> np.ndarray:
        """Per feature: mean absolute change in the probability when that
        feature's values are shuffled across the rows of `X`."""
        rng = np.random.default_rng(seed)
        baseline = self.positive_probability(X)
        effects = np.empty(X.shape[1])
        for column in range(X.shape[1]):
            shuffled = X.copy()
            shuffled[:, column] = rng.permutation(shuffled[:, column])
            effects[column] = np.abs(self.positive_probability(shuffled) - baseline).mean()
        return effects


def fit_pooled_net(X: np.ndarray, y: np.ndarray, seed: int, params: dict) -> PooledNet:
    """Train on rows `X` with 0/1 labels `y`. `params` overrides
    `DEFAULT_MLP_PARAMS`; its extra key `members` sets how many nets are averaged."""
    params = {**DEFAULT_MLP_PARAMS, **params}
    count = int(params.pop("members", DEFAULT_MEMBERS))
    if count < 1:
        raise ValueError("members must be at least 1")
    # A feature can be missing for the whole training window (no sector data)
    empty = np.isnan(X).all(axis=0)
    median = np.zeros(X.shape[1])
    median[~empty] = np.nanmedian(X[:, ~empty], axis=0)
    filled = np.where(np.isnan(X), median, X)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    std[std < 1e-8] = 1.0

    net = PooledNet([], median, mean, std)
    inputs = net._inputs(X)
    for member in range(count):
        model = MLPClassifier(**params, random_state=seed * 1000 + member)
        # The matrices of a mini-batch are too small to gain from several BLAS
        # threads; the default (one per core) is several times slower
        with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings():
            # The epoch count is fixed on purpose
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(inputs, y.astype(int))
        net.members.append(model)
    return net
