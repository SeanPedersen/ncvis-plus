# cython: language_level=3, boundscheck=False, wraparound=False
"""Thin Cython bindings to the C++ core (csrc/ncvis.hpp). Validation lives in the Python API."""

import numpy as np

cimport numpy as cnp
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libcpp.vector cimport vector

cnp.import_array()


cdef extern from "ncvis.hpp" namespace "ncvis":
    cdef cppclass Graph:
        vector[size_t] offsets
        vector[uint32_t] targets
        vector[float] weights

    cdef cppclass LayoutParams:
        size_t dim
        float a, b, learning_rate, learning_rate_Q
        uint64_t seed
        int n_threads
        vector[uint32_t] noise_plan
        uint32_t local_epochs
        float local_share, local_cell_points
        const float *global_data
        size_t global_data_dim
        vector[float] global_plan
        uint32_t global_steps, global_points, global_landmarks, global_reuse
        float global_mix

    cdef cppclass RepairParams:
        size_t map_neighbors, max_unit
        float group_radii, offset_radii, cell_points
        uint32_t max_passes
        uint8_t max_hanger_links
        float max_move, group_share
        const float *X
        size_t n_features
        uint64_t seed
        int n_threads

    cdef cppclass RepairStats:
        uint32_t passes
        uint64_t moved_points, moved_units, checked_points

    void c_hnsw_knn "ncvis::hnsw_knn"(const float *X, size_t n_points, size_t dim, size_t k,
                                      size_t M, size_t ef_construction, size_t ef_search,
                                      size_t seed, int n_threads, int64_t *indices_out) except + nogil
    Graph c_symmetrize "ncvis::symmetrize"(const int64_t *indices, size_t n_points, size_t k,
                                           float one_sided, int n_threads) except + nogil
    void c_optimize "ncvis::optimize"(const Graph &graph, float *Y, size_t n_points,
                                      const LayoutParams &params) except + nogil
    RepairStats c_repair_orphans "ncvis::repair_orphans"(const int64_t *knn, size_t n_points, size_t k,
                                                         float *Y, size_t dim,
                                                         const RepairParams &params) except + nogil


def hnsw_knn(const float[:, ::1] X, size_t k, size_t M, size_t ef_construction, size_t ef_search,
             size_t seed, int n_threads):
    """kNN indices [n_points, k] of every row of X, nearest first, without the point itself."""
    indices = np.empty((X.shape[0], k), dtype=np.int64)
    cdef int64_t[:, ::1] out = indices
    with nogil:
        c_hnsw_knn(&X[0, 0], X.shape[0], X.shape[1], k, M, ef_construction, ef_search, seed,
                   n_threads, &out[0, 0])
    return indices


def embed(const int64_t[:, ::1] knn, float[:, ::1] Y, float a, float b, float learning_rate,
          float learning_rate_Q, const uint32_t[::1] noise_plan, uint64_t seed, int n_threads,
          uint32_t local_epochs=0, float local_share=0.99, float local_cell_points=64,
          float one_sided=1, const float[:, ::1] global_data=None,
          const float[::1] global_plan=None, uint32_t global_steps=0, uint32_t global_points=65536,
          uint32_t global_landmarks=64, float global_mix=0.5, uint32_t global_reuse=1):
    """Symmetrize the kNN graph (one-sided edges weighted `one_sided`) and optimize
    Y [n_points, dim] in place, with the global term when `global_data` and `global_plan` are given."""
    cdef LayoutParams params
    params.dim = Y.shape[1]
    params.a = a
    params.b = b
    params.learning_rate = learning_rate
    params.learning_rate_Q = learning_rate_Q
    params.seed = seed
    params.n_threads = n_threads
    params.noise_plan.assign(&noise_plan[0], &noise_plan[0] + noise_plan.shape[0])
    params.local_epochs = local_epochs
    params.local_share = local_share
    params.local_cell_points = local_cell_points
    if global_data is not None and global_plan is not None:
        params.global_data = &global_data[0, 0]
        params.global_data_dim = global_data.shape[1]
        params.global_plan.assign(&global_plan[0], &global_plan[0] + global_plan.shape[0])
        params.global_steps = global_steps
        params.global_points = global_points
        params.global_landmarks = global_landmarks
        params.global_mix = global_mix
        params.global_reuse = global_reuse
    cdef Graph graph
    with nogil:
        graph = c_symmetrize(&knn[0, 0], knn.shape[0], knn.shape[1], one_sided, n_threads)
        c_optimize(graph, &Y[0, 0], Y.shape[0], params)


def repair_orphans(const int64_t[:, ::1] knn, float[:, ::1] Y, size_t map_neighbors, size_t max_unit,
                   float group_radii, float offset_radii, float cell_points, uint32_t max_passes,
                   float max_move, uint64_t seed, int n_threads, const float[:, ::1] X=None,
                   uint8_t max_hanger_links=1, float group_share=1):
    """Move orphans, islands of up to `max_unit` points and hangers cut off from their kNN
    neighbours in Y (2D/3D) back beside them, in place; moves longer than `max_move` x the RMS map
    spread (0 = no limit) are skipped. With X (rows as in knn), suspects' lists are first verified
    against their exact 2-hop k nearest. Returns (passes, moved points, moved units, checked points)."""
    if X is not None and X.shape[0] != knn.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows, knn {knn.shape[0]}")
    cdef RepairParams params
    params.map_neighbors = map_neighbors
    params.max_unit = max_unit
    params.group_radii = group_radii
    params.offset_radii = offset_radii
    params.cell_points = cell_points
    params.max_passes = max_passes
    params.max_move = max_move
    params.max_hanger_links = max_hanger_links
    params.group_share = group_share
    if X is not None:
        params.X = &X[0, 0]
        params.n_features = X.shape[1]
    params.seed = seed
    params.n_threads = n_threads
    cdef RepairStats stats
    with nogil:
        stats = c_repair_orphans(&knn[0, 0], knn.shape[0], knn.shape[1], &Y[0, 0], Y.shape[1], params)
    return stats.passes, stats.moved_points, stats.moved_units, stats.checked_points
