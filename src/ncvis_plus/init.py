"""Initial layouts: PCA (default) or Gaussian noise, scaled so the first axis has std `scale`.

PCA init is what gives NCVis+ its global structure: from random or NCVis's spectral init the
layout keeps about half of t-SNE's random-pair Spearman correlation, from PCA it matches t-SNE at
512k points. The PCA is fitted on a row sample and all rows are projected without a centred copy
of X, so it adds little time and memory.

The leading components come from a randomized block power iteration on the sample's covariance
(`n_components + PCA_OVERSAMPLE` directions, `PCA_POWER_ITERATIONS` rounds, then a small
eigensolve), not from a full SVD: only the few wanted directions are ever computed, in float32
products over the sample, with the mean subtracted algebraically. A thin SVD of 20k x 512 cost
2-11 s, longer than the rest of a 2k-18k point embedding.
"""

import numpy as np

PCA_FIT_ROWS = 20_000
PCA_OVERSAMPLE = 8
PCA_POWER_ITERATIONS = 6


def pca_init(X: np.ndarray, n_components: int, scale: float, seed: int) -> np.ndarray:
    return init_from_projection(pca_projection(X, n_components, seed), n_components, scale, seed)


def pca_projection(X: np.ndarray, n_dims: int, seed: int) -> np.ndarray:
    """[n_points, min(n_dims, n_features)] float32 scores on the leading principal axes."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), min(PCA_FIT_ROWS, len(X)), replace=False)
    sample = np.ascontiguousarray(X[np.sort(rows)], dtype=np.float32)
    components = leading_components(sample, n_dims, rng)
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    return np.ascontiguousarray(X @ components - (mean @ components), dtype=np.float32)


def init_from_projection(projection: np.ndarray, n_components: int, scale: float, seed: int) -> np.ndarray:
    """PCA init from (at least the leading n_components) PCA scores."""
    Y = projection[:, :n_components]
    if Y.shape[1] < n_components:  # fewer input features than embedding dimensions
        rng = np.random.default_rng(seed)
        Y = np.hstack([Y, rng.standard_normal((len(Y), n_components - Y.shape[1]), dtype=np.float32)])
    return _scaled(np.asarray(Y, dtype=np.float32), scale)


def leading_components(sample: np.ndarray, n_components: int, rng: np.random.Generator) -> np.ndarray:
    """[d, k] float32 orthonormal top-k principal axes of `sample` rows (k <= d), largest first."""
    n_features = sample.shape[1]
    k = min(n_components, n_features)
    block = min(n_features, k + PCA_OVERSAMPLE)
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)

    def covariance_times(basis: np.ndarray) -> np.ndarray:
        # (S - 1 mean^T)^T (S - 1 mean^T) B without forming the centred S.
        projected = sample @ basis - mean @ basis
        return sample.T @ projected - np.outer(mean, projected.sum(axis=0))

    basis = np.linalg.qr(rng.standard_normal((n_features, block)).astype(np.float32))[0]
    for _ in range(PCA_POWER_ITERATIONS):
        basis = np.linalg.qr(covariance_times(basis))[0].astype(np.float32)
    # Rayleigh-Ritz: exact eigenvectors of the covariance restricted to the converged block.
    small = basis.T.astype(np.float64) @ covariance_times(basis).astype(np.float64)
    values, vectors = np.linalg.eigh((small + small.T) / 2)
    top = np.argsort(values)[::-1][:k]
    return np.ascontiguousarray(basis @ vectors[:, top].astype(np.float32), dtype=np.float32)


def random_init(n_points: int, n_components: int, scale: float, seed: int) -> np.ndarray:
    Y = np.random.default_rng(seed).standard_normal((n_points, n_components), dtype=np.float32)
    return _scaled(Y, scale)


def _scaled(Y: np.ndarray, scale: float) -> np.ndarray:
    first_std = float(Y[:, 0].std())
    factor = scale / first_std if first_std > 0 else scale
    return np.ascontiguousarray(Y * factor, dtype=np.float32)
