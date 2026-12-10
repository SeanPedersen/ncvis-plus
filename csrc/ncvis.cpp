// NCVis+ core. See ncvis.hpp for the interface.
//
// Layout changes over stock NCVis 1.5.13 (same objective):
// - one powf per sample instead of two, none for the Cauchy kernel (a = b = 1);
// - pcg32 with a multiply-shift range instead of pcg64 with std::uniform_int_distribution;
// - a CSR graph with 32-bit targets instead of a vector of size_t pairs;
// - the negatives of an edge are drawn up front and their rows prefetched. With every thread
//   writing to random rows, the load of a negative's position otherwise stalls the loop on
//   cross-core cache traffic (half of the loop's time in a profile at 100k x 36 threads);
// - the samples of an edge are applied in blocks of 8 that share one snapshot of the source
//   point and of Q, instead of one after the other: 1.4x faster layout at 100k-512k x 36 threads.
//   At equal time (13-14 instead of 10 negatives) every quality score is equal or better;
// - in the last `local_epochs` epochs (2D/3D) negatives are drawn mostly from the grid cells around
//   the source point and the mixture density enters the NCE ratio (local_noise.hpp): local
//   trustworthiness above FFT t-SNE at 100k-512k, for +11-22% layout time.
#include "ncvis.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

#include <hnswlib/hnswlib.h>
#include <pcg_random.hpp>

#include "global_term.hpp"
#include "local_noise.hpp"
#include "orphan_repair.hpp"

namespace ncvis {

void hnsw_knn(const float *X, size_t n_points, size_t dim, size_t k, size_t M,
              size_t ef_construction, size_t ef_search, size_t seed, int n_threads,
              int64_t *indices_out) {
    if (k == 0 || k >= n_points) {
        throw std::invalid_argument("hnsw_knn: need 0 < k < n_points");
    }
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, n_points, M, ef_construction, seed);
    index.addPoint(X, 0);  // the first point goes in alone: hnswlib needs an entry point
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 256)
    for (long long i = 1; i < (long long)n_points; ++i) {
        index.addPoint(X + i * dim, (size_t)i);
    }
    index.setEf(std::max(ef_search, k + 1));
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 256)
    for (long long i = 0; i < (long long)n_points; ++i) {
        auto result = index.searchKnn(X + i * dim, k + 1);  // max-heap: farthest on top
        std::vector<int64_t> found;
        found.reserve(k + 1);
        while (!result.empty()) {
            found.push_back((int64_t)result.top().second);
            result.pop();
        }
        std::reverse(found.begin(), found.end());  // nearest first
        auto self = std::find(found.begin(), found.end(), (int64_t)i);
        if (self != found.end()) {
            found.erase(self);
        }
        found.resize(k, found.empty() ? 0 : found.back());
        std::copy(found.begin(), found.end(), indices_out + i * k);
    }
}

Graph symmetrize(const int64_t *indices, size_t n_points, size_t k, float one_sided, int n_threads) {
    struct Entry {
        uint32_t target;
        uint8_t directions;  // OUTGOING: target in kNN(i), INCOMING: i in kNN(target)
    };
    constexpr uint8_t OUTGOING = 1, INCOMING = 2, MUTUAL = OUTGOING | INCOMING;
    std::vector<size_t> degree(n_points, 0);
    for (size_t i = 0; i < n_points; ++i) {
        for (size_t j = 0; j < k; ++j) {
            const int64_t other = indices[i * k + j];
            if (other < 0 || (size_t)other >= n_points) {
                throw std::invalid_argument("symmetrize: neighbour index out of range");
            }
            ++degree[i];
            ++degree[other];
        }
    }
    std::vector<size_t> offsets(n_points + 1, 0);
    for (size_t i = 0; i < n_points; ++i) {
        offsets[i + 1] = offsets[i] + degree[i];
    }
    std::vector<Entry> entries(offsets[n_points]);
    std::vector<size_t> fill(offsets.begin(), offsets.end() - 1);
    for (size_t i = 0; i < n_points; ++i) {
        for (size_t j = 0; j < k; ++j) {
            const size_t other = (size_t)indices[i * k + j];
            entries[fill[i]++] = {(uint32_t)other, OUTGOING};
            entries[fill[other]++] = {(uint32_t)i, INCOMING};
        }
    }
    // Sort each row, merge duplicates and drop self loops.
    std::vector<size_t> kept(n_points);
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1024)
    for (long long i = 0; i < (long long)n_points; ++i) {
        Entry *row = entries.data() + offsets[i];
        const size_t len = offsets[i + 1] - offsets[i];
        std::sort(row, row + len, [](const Entry &x, const Entry &y) { return x.target < y.target; });
        size_t out = 0;
        for (size_t r = 0; r < len; ++r) {
            if (row[r].target == (uint32_t)i) continue;
            if (out > 0 && row[out - 1].target == row[r].target) {
                row[out - 1].directions |= row[r].directions;
            } else {
                row[out++] = row[r];
            }
        }
        kept[i] = out;
    }
    Graph graph;
    graph.offsets.assign(n_points + 1, 0);
    for (size_t i = 0; i < n_points; ++i) graph.offsets[i + 1] = graph.offsets[i] + kept[i];
    graph.targets.resize(graph.offsets[n_points]);
    const bool weighted = one_sided != 1.f;
    if (weighted) graph.weights.resize(graph.offsets[n_points]);
    size_t n_mutual = 0;
    for (size_t i = 0; i < n_points; ++i) {
        for (size_t r = 0; r < kept[i]; ++r) {
            const Entry &e = entries[offsets[i] + r];
            const size_t at = graph.offsets[i] + r;
            graph.targets[at] = e.target;
            n_mutual += e.directions == MUTUAL;
            if (weighted) graph.weights[at] = e.directions == MUTUAL ? 1.f : one_sided;
        }
    }
    if (weighted && !graph.weights.empty()) {
        const double mean = ((double)n_mutual + one_sided * (double)(graph.weights.size() - n_mutual)) /
                            graph.weights.size();
        for (float &w : graph.weights) w = (float)(w / mean);
    }
    return graph;
}

namespace {

// Samples of an edge are processed in blocks that share one snapshot of yi and Q. Updating both
// after every sample makes each sample wait on the previous one's powf, expf and divisions; the
// blocks let the core overlap them. 8 keeps local quality within 0.001 of per-sample updates.
constexpr uint32_t SNAPSHOT_BLOCK = 8;

// Per-thread snapshot of yi and its accumulated shift. Fixed-size for the common dims, so the
// compiler keeps it in registers; heap-backed for any other dim (DIM = 0).
template <size_t DIM>
struct Snapshot {
    float yi[DIM], delta[DIM];
    explicit Snapshot(size_t) {}
};

template <>
struct Snapshot<0> {
    std::vector<float> yi, delta;
    explicit Snapshot(size_t dim) : yi(dim), delta(dim) {}
};

// Grid layout for the local phase: compiled for 2D and 3D only (the runtime-dim path keeps
// uniform noise throughout).
template <size_t DIM>
constexpr bool HAS_LOCAL_PHASE = DIM == 2 || DIM == 3;
constexpr uint64_t GRID_STREAM = 1u << 20;  // pcg32 stream of the grid offsets, apart from threads'

template <size_t DIM>
void optimize_dim(const Graph &graph, float *Y, size_t n_points, const LayoutParams &params) {
    constexpr size_t GRID_DIM = HAS_LOCAL_PHASE<DIM> ? DIM : 2;
    using Grid = local_noise::Grid<GRID_DIM>;
    using Block = local_noise::Block<GRID_DIM>;
    const size_t dim = DIM ? DIM : params.dim;
    const float a = params.a, b = params.b;
    const bool cauchy = (a == 1.f && b == 1.f);
    const float min_d2 = 1e-12f;
    const float max_shift = 4.f;
    const size_t prefetch_ahead = 8;
    const size_t n_edges = graph.targets.size();
    const int n_epochs = (int)params.noise_plan.size();
    const uint32_t max_noise = *std::max_element(params.noise_plan.begin(), params.noise_plan.end());
    const uint32_t *targets = graph.targets.data();
    const size_t *offsets = graph.offsets.data();
    const float *edge_weights = graph.weights.empty() ? nullptr : graph.weights.data();
    float Q = 0.f;
    float Q_sum = 0.f;

    const int local_epochs = HAS_LOCAL_PHASE<DIM> ? (int)std::min<uint32_t>(params.local_epochs, n_epochs) : 0;
    const int local_start = n_epochs - local_epochs;
    const float local_share = params.local_share;
    const float uniform_share = 1 - local_share;
    const uint32_t local_threshold = (uint32_t)std::min(local_share * 4294967296.0, 4294967295.0);
    const float n_points_f = (float)n_points;
    Grid grid;
    pcg32 grid_rng(params.seed, GRID_STREAM);
    auto rebuild_grid = [&] {
        if constexpr (HAS_LOCAL_PHASE<DIM>) {
            local_noise::rebuild(grid, Y, n_points, params.local_cell_points, grid_rng);
        }
    };
    if (local_epochs > 0 && local_start == 0) rebuild_grid();
    const bool has_global = HAS_LOCAL_PHASE<DIM> && params.global_data && params.global_steps > 0 &&
                            params.global_plan.size() == (size_t)n_epochs;
    std::unique_ptr<global_term::Term<GRID_DIM>> global;
    if (has_global) {
        global = std::make_unique<global_term::Term<GRID_DIM>>(
            params.global_data, params.global_data_dim, n_points,
            (uint32_t)std::min<size_t>(params.global_points, n_points),
            (uint32_t)std::min<size_t>(params.global_landmarks, n_points), params.global_reuse,
            params.seed, params.n_threads);
    }

#pragma omp parallel num_threads(params.n_threads)
    {
        const int n_threads = omp_get_num_threads();
        pcg32 rng(params.seed, (uint64_t)omp_get_thread_num());
        const uint64_t n_points64 = n_points;
        std::vector<uint32_t> others(max_noise + 1);
        std::vector<uint8_t> drawn_local(max_noise + 1);
        std::vector<float> inv_density(max_noise + 1);  // 1 / (N p_noise(j | i)), uniform = 1
        Snapshot<DIM> snap(dim);

        for (int epoch = 0; epoch < n_epochs; ++epoch) {
            if constexpr (HAS_LOCAL_PHASE<DIM>) {
                if (has_global && params.global_plan[epoch] > 0) {
                    for (uint32_t g = 0; g < params.global_steps; ++g) {
                        global->step(Y, graph, params.global_plan[epoch], params.global_mix);
                    }
                }
            }
            const float progress = (float)epoch / n_epochs;
            const float step = params.learning_rate * (1 - progress * progress);
            const uint32_t n_noise = params.noise_plan[epoch];
            const float inv_noise = n_noise ? 1.f / n_noise : 0.f;
            const bool local = epoch >= local_start && n_noise != 0;
            float Q_local = Q;
#pragma omp for nowait schedule(static)
            for (long long i = 0; i < (long long)n_points; ++i) {
                float *yi = Y + (size_t)i * dim;
                const Block block = local ? Block(grid, &grid.coords[(size_t)i * GRID_DIM]) : Block{};
                const float local_density = local ? local_share * n_points_f / block.total : 0.f;
                for (size_t edge = offsets[i]; edge < offsets[i + 1]; ++edge) {
                    if (edge + prefetch_ahead < n_edges) {
                        __builtin_prefetch(Y + (size_t)targets[edge + prefetch_ahead] * dim);
                    }
                    const float edge_step = edge_weights ? step * edge_weights[edge] : step;
                    others[0] = targets[edge];
                    drawn_local[0] = 0;
                    for (uint32_t s = 1; s <= n_noise; ++s) {
                        uint32_t other;
                        bool from_block;
                        do {
                            from_block = local && rng() < local_threshold;
                            other = from_block
                                        ? grid.order[block.slot((uint32_t)(((uint64_t)rng() * block.total) >> 32))]
                                        : (uint32_t)(((uint64_t)rng() * n_points64) >> 32);
                        } while (other == (uint32_t)i);
                        others[s] = other;
                        drawn_local[s] = from_block;
                        __builtin_prefetch(Y + (size_t)other * dim);
                        if (local && !from_block) __builtin_prefetch(&grid.coords[(size_t)other * GRID_DIM]);
                    }
                    if (local) {
                        for (uint32_t s = 0; s <= n_noise; ++s) {
                            const bool near = drawn_local[s] || block.contains(&grid.coords[(size_t)others[s] * GRID_DIM]);
                            inv_density[s] = 1 / ((near ? local_density : 0.f) + uniform_share);
                        }
                    }
                    for (uint32_t block = 0; block <= n_noise; block += SNAPSHOT_BLOCK) {
                        const uint32_t block_end = std::min(block + SNAPSHOT_BLOCK, n_noise + 1);
                        for (size_t c = 0; c < dim; ++c) {
                            snap.yi[c] = yi[c];
                            snap.delta[c] = 0.f;
                        }
                        const float noise_scale = inv_noise * expf(-Q_local);
                        float w_sum = 0.f;
                        for (uint32_t s = block; s < block_end; ++s) {
                            float *yo = Y + (size_t)others[s] * dim;
                            float d2 = 0;
                            for (size_t c = 0; c < dim; ++c) {
                                const float diff = yo[c] - snap.yi[c];
                                d2 += diff * diff;
                            }
                            float q, kernel_grad;  // kernel_grad = 2ab q d2^(b-1)
                            if (cauchy) {
                                q = 1 / (1 + d2);
                                kernel_grad = 2 * q;
                            } else {
                                const float d2_safe = d2 > min_d2 ? d2 : min_d2;
                                const float d2_pow_b = powf(d2_safe, b);
                                q = 1 / (1 + a * d2_pow_b);
                                kernel_grad = 2 * a * b * q * d2_pow_b / d2_safe;
                            }
                            float w = 1.f;  // no negatives this epoch: plain attraction
                            if (n_noise != 0) {
                                float ratio = q * noise_scale;
                                if (local) ratio *= inv_density[s];
                                w = (s == 0) ? 1 / (1 + ratio) : -ratio / (1 + ratio);
                                w_sum += w;
                                w *= kernel_grad;
                            }
                            for (size_t c = 0; c < dim; ++c) {
                                float shift = (yo[c] - snap.yi[c]) * w * edge_step;
                                shift = shift > max_shift ? max_shift : (shift < -max_shift ? -max_shift : shift);
                                snap.delta[c] += shift;
                                yo[c] -= shift;
                            }
                        }
                        for (size_t c = 0; c < dim; ++c) {
                            yi[c] += snap.delta[c];
                        }
                        Q_local -= w_sum * params.learning_rate_Q;
                    }
                }
            }
#pragma omp atomic
            Q_sum += Q_local;
#pragma omp barrier
#pragma omp single
            {
                Q = Q_sum / n_threads;
                Q_sum = 0.f;
                if (local_epochs > 0 && epoch + 1 >= local_start && epoch + 1 < n_epochs) rebuild_grid();
            }
        }
    }
}

}  // namespace

void optimize(const Graph &graph, float *Y, size_t n_points, const LayoutParams &params) {
    if (n_points < 2 || graph.targets.empty() || params.noise_plan.empty()) {
        return;
    }
    switch (params.dim) {
        case 2: return optimize_dim<2>(graph, Y, n_points, params);
        case 3: return optimize_dim<3>(graph, Y, n_points, params);
        default: return optimize_dim<0>(graph, Y, n_points, params);
    }
}

RepairStats repair_orphans(const int64_t *knn, size_t n_points, size_t k, float *Y, size_t dim,
                           const RepairParams &params) {
    if (n_points < 2 || (dim != 2 && dim != 3)) {
        return {};
    }
    orphan_repair::Params p;
    p.map_neighbors = params.map_neighbors;
    p.max_unit = params.max_unit;
    p.group_radii = params.group_radii;
    p.offset_radii = params.offset_radii;
    p.cell_points = params.cell_points;
    p.max_passes = params.max_passes;
    p.max_hanger_links = params.max_hanger_links;
    p.max_move = params.max_move;
    p.group_share = params.group_share;
    p.X = params.X;
    p.n_features = params.n_features;
    p.seed = params.seed;
    p.n_threads = params.n_threads;
    const orphan_repair::Stats stats = dim == 2 ? orphan_repair::repair<2>(knn, n_points, k, Y, p)
                                                : orphan_repair::repair<3>(knn, n_points, k, Y, p);
    return {stats.passes, stats.moved_points, stats.moved_units, stats.checked_points};
}

}  // namespace ncvis
