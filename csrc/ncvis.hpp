// NCVis+ core: kNN search (HNSW), graph symmetrization and the noise-contrastive layout.
//
// The layout is NCVis (Artemenkov & Panov, 2020): Hogwild SGD on a noise-contrastive estimation
// objective with the kernel q(d) = 1 / (1 + a d^(2b)) and a learned normalization constant Q.
// Python builds the kNN graph (RINND by default, or `hnsw_knn` here) and the initial layout;
// this module only symmetrizes the graph and optimizes the layout in place.
#ifndef NCVIS_PLUS_HPP
#define NCVIS_PLUS_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ncvis {

// Approximate kNN of every row of X [n_points, dim] (squared L2), written to
// indices_out [n_points, k] without the point itself.
void hnsw_knn(const float *X, size_t n_points, size_t dim, size_t k, size_t M,
              size_t ef_construction, size_t ef_search, size_t seed, int n_threads,
              int64_t *indices_out);

// Undirected neighbour lists as CSR: row i's neighbours are targets[offsets[i] .. offsets[i+1]),
// with one weight per entry (empty = all 1).
struct Graph {
    std::vector<size_t> offsets;
    std::vector<uint32_t> targets;
    std::vector<float> weights;
};

// Union of the kNN graph [n_points, k] and its transpose, without duplicates or self loops.
// A one-sided edge (j in kNN(i) but not i in kNN(j)) weighs `one_sided` relative to a mutual one,
// normalized to mean 1: kNN hubs collect most one-sided edges, and at full weight they pull
// unrelated points together. No weights are stored when one_sided == 1.
Graph symmetrize(const int64_t *indices, size_t n_points, size_t k, float one_sided, int n_threads);

struct LayoutParams {
    size_t dim;                       // embedding dimensions
    float a, b;                       // kernel q(d) = 1 / (1 + a d^(2b))
    float learning_rate;              // decays as learning_rate * (1 - (epoch / n_epochs)^2)
    float learning_rate_Q;            // step of the log normalization constant
    uint64_t seed;
    int n_threads;
    std::vector<uint32_t> noise_plan; // negative samples per edge, one entry per epoch
    // Local phase (2D/3D only): in the last `local_epochs` epochs a share `local_share` (< 1) of
    // the negatives comes from the grid cells around the source point, with `local_cell_points`
    // points per cell on average (see local_noise.hpp).
    uint32_t local_epochs = 0;
    float local_share = 0.99f;
    float local_cell_points = 64.f;
    // Global term (2D/3D only, see global_term.hpp): `global_steps` steps at the start of every
    // epoch with a weight from `global_plan` (one entry per epoch, 0 = off), measured against the
    // data rows `global_data` [n_points, global_data_dim].
    const float *global_data = nullptr;
    size_t global_data_dim = 0;
    std::vector<float> global_plan;
    uint32_t global_steps = 0;
    uint32_t global_points = 65536;
    uint32_t global_landmarks = 64;
    uint32_t global_reuse = 1;        // steps that share one sample of points and landmarks
    float global_mix = 0.5f;
};

// Optimizes Y [n_points, dim] in place, starting from its current values.
void optimize(const Graph &graph, float *Y, size_t n_points, const LayoutParams &params);

}  // namespace ncvis

#endif  // NCVIS_PLUS_HPP
