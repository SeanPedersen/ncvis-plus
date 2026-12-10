"""End-to-end: NCVisPlus separates clusters and preserves neighbourhoods on synthetic data."""

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.datasets import make_blobs
from sklearn.manifold import trustworthiness
from sklearn.neighbors import KNeighborsClassifier

from ncvis_plus import NCVisPlus, _core

N_POINTS = 3000
N_FEATURES = 32
N_CLUSTERS = 6
THREADS = 4


@pytest.fixture(scope="module")
def blobs():
    X, labels = make_blobs(N_POINTS, N_FEATURES, centers=N_CLUSTERS, cluster_std=2.0, random_state=0)
    return X.astype(np.float32), labels


def cluster_accuracy(Y, labels):
    half = len(Y) // 2
    model = KNeighborsClassifier(10).fit(Y[:half], labels[:half])
    return model.score(Y[half:], labels[half:])


@pytest.mark.parametrize("knn", ["rinnd", "hnsw"])
def test_embedding_keeps_clusters_and_neighbourhoods(blobs, knn):
    X, labels = blobs
    Y = NCVisPlus(knn=knn, n_jobs=THREADS, random_state=0).fit_transform(X)
    assert Y.shape == (N_POINTS, 2) and Y.dtype == np.float32
    assert np.isfinite(Y).all()
    assert cluster_accuracy(Y, labels) > 0.98
    assert trustworthiness(X, Y, n_neighbors=10) > 0.85


def test_precomputed_knn_skips_search(blobs):
    X, labels = blobs
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    knn = np.argsort(d2, axis=1)[:, :15]
    Y = NCVisPlus(n_jobs=THREADS, random_state=0).fit_transform(X, knn_indices=knn)
    assert cluster_accuracy(Y, labels) > 0.98


def test_single_thread_is_deterministic(blobs):
    X, _ = blobs
    first = NCVisPlus(knn="hnsw", n_jobs=1, random_state=1).fit_transform(X)
    second = NCVisPlus(knn="hnsw", n_jobs=1, random_state=1).fit_transform(X)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("options", [{"init": "random"}, {"metric": "cosine"}, {"a": 1.0, "b": 1.0},
                                     {"n_components": 3}, {"n_components": 4}, {"local_epochs": 50},
                                     {"local_share": 0.0}, {"local_cell_points": 1},
                                     {"one_sided_weight": 1.0}, {"global_weight": 0.0},
                                     {"global_dims": 8}, {"global_points": 10, "global_landmarks": 10_000},
                                     {"global_reuse": 1, "global_mix": 0.0}])
def test_options_produce_finite_layouts(blobs, options):
    X, _ = blobs
    Y = NCVisPlus(n_jobs=THREADS, random_state=0, **options).fit_transform(X)
    assert Y.shape == (N_POINTS, options.get("n_components", 2))
    assert np.isfinite(Y).all()


@pytest.mark.parametrize("n_components", [2, 3])
def test_local_phase_is_deterministic_and_sharpens_neighbourhoods(blobs, n_components):
    X, _ = blobs
    options ={"knn": "hnsw", "n_components": n_components, "n_jobs": 1, "random_state": 2}
    uniform = NCVisPlus(local_epochs=0, **options).fit_transform(X)
    local = NCVisPlus(**options).fit_transform(X)
    assert np.array_equal(local, NCVisPlus(**options).fit_transform(X))
    assert not np.array_equal(local, uniform)
    assert trustworthiness(X, local, n_neighbors=10) >= trustworthiness(X, uniform, n_neighbors=10)


def test_array_init_is_used(blobs):
    X, _ = blobs
    init = np.random.default_rng(0).standard_normal((N_POINTS, 2)).astype(np.float32)
    model = NCVisPlus(init=init, n_epochs=1, n_negative=1, learning_rate=1e-6, global_weight=0, orphan_passes=0,
                      n_jobs=THREADS)
    assert np.allclose(model.fit_transform(X), init, atol=1e-3)


@pytest.mark.parametrize("options", [{"knn": "annoy"}, {"init": "spectral"}, {"a": 1.0},
                                     {"metric": "manhattan"}, {"local_epochs": -1}, {"local_share": 1.0},
                                     {"local_cell_points": 0}, {"one_sided_weight": 0},
                                     {"global_weight": -1}, {"global_mix": 1.5}, {"global_steps": 0},
                                     {"global_dims": 0}, {"orphan_passes": -1}, {"orphan_unit": 0}, {"orphan_neighbors": -1},
                                     {"orphan_max_move": -1}])
def test_invalid_options_raise(blobs, options):
    X, _ = blobs
    with pytest.raises(ValueError):
        NCVisPlus(**options).fit_transform(X)


def test_bad_knn_indices_raise(blobs):
    X, _ = blobs
    with pytest.raises(ValueError):
        NCVisPlus().fit_transform(X, knn_indices=np.full((N_POINTS, 5), N_POINTS))


def pair_correlation(X, Y, n_pairs=20_000):
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, len(X), (2, n_pairs))
    data = np.linalg.norm(X[first] - X[second], axis=1)
    layout = np.linalg.norm(Y[first] - Y[second], axis=1)
    return spearmanr(data, layout).statistic


@pytest.mark.parametrize("n_components", [2, 3])
def test_global_term_is_deterministic_and_raises_pair_correlation(blobs, n_components):
    X, labels = blobs
    options = {"knn": "hnsw", "n_components": n_components, "n_jobs": 1, "random_state": 3}
    plain = NCVisPlus(global_weight=0, **options).fit_transform(X)
    with_global = NCVisPlus(**options).fit_transform(X)
    assert np.array_equal(with_global, NCVisPlus(**options).fit_transform(X))
    assert pair_correlation(X, with_global) > pair_correlation(X, plain)
    assert cluster_accuracy(with_global, labels) > 0.98



def orphan_share(Y, knn, map_neighbors=5):
    nearest = np.argsort(np.linalg.norm(Y[:, None] - Y[None], axis=2), axis=1)[:, 1:map_neighbors + 1]
    return 1 - (nearest[:, :, None] == knn[:, None, :]).any(axis=(1, 2)).mean()


@pytest.mark.parametrize("n_components", [2, 3])
def test_orphan_repair_brings_scattered_points_back_independent_of_threads(blobs, n_components):
    X, _ = blobs
    X = np.ascontiguousarray(X[:1000], dtype=np.float32)
    knn = np.argsort(np.linalg.norm(X[:, None] - X[None], axis=2), axis=1)[:, 1:16].astype(np.int64)
    Y = NCVisPlus(n_components, orphan_passes=0, random_state=0).fit_transform(X, knn_indices=knn)
    rng = np.random.default_rng(0)
    scattered = rng.choice(len(Y), 50, replace=False)
    Y[scattered] = rng.uniform(Y.min(axis=0), Y.max(axis=0), (50, n_components)).astype(np.float32)
    # Wrong list entries the exact 2-hop check has to push out.
    noisy = knn.copy()
    noisy[scattered, -3:] = rng.integers(0, len(X), (50, 3))
    repaired = {}
    for threads in (1, 4):
        repaired[threads] = Y.copy()
        passes, moved, _, checked = _core.repair_orphans(noisy, repaired[threads], 5, 4, 2.0, 1.0, 16.0, 32, 0, 7,
                                                         threads, X, 1, 0.25)
        assert passes >= 1 and moved >= 40 and checked >= 50
    assert np.array_equal(repaired[1], repaired[4])
    assert orphan_share(repaired[1], knn) < orphan_share(Y, knn) / 2


def test_repair_lists_come_from_a_wider_search_up_to_the_size_limit(blobs, monkeypatch):
    from ncvis_plus import estimator

    X, _ = blobs
    X = np.ascontiguousarray(X[:1000], dtype=np.float32)
    exact = np.argsort(np.linalg.norm(X[:, None] - X[None], axis=2), axis=1)[:, 1:16]
    knn = exact[:, ::-1].copy()  # any k = 15 lists: only their width matters here
    lists, check_data = NCVisPlus(random_state=0)._repair_lists(knn, X, 0, 2)
    assert check_data is None and lists.shape == knn.shape and lists.flags.c_contiguous
    recall = np.mean([len(np.intersect1d(a, b)) for a, b in zip(lists, exact)]) / 15
    assert recall > 0.95
    for model in (NCVisPlus(orphan_neighbors=15), NCVisPlus(orphan_neighbors=0)):
        lists, check_data = model._repair_lists(knn, X, 0, 2)
        assert lists is knn and check_data is X
    monkeypatch.setattr(estimator, "ORPHAN_LISTS_MAX_POINTS", len(X) - 1)
    lists, check_data = NCVisPlus()._repair_lists(knn, X, 0, 2)
    assert lists is knn and check_data is X
