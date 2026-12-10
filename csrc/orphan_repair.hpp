// Orphan repair after the layout: moves points (and groups of up to `max_unit` points) that are cut
// off from their kNN neighbours in the map back beside them.
//
// A link i -> j exists when j is among the `map_neighbors` nearest map neighbours of i and in i's
// kNN list. Points joined by links (in either direction) form components; a component of at most
// `max_unit` points has no link to the rest of the map. Such a unit (a single point is an orphan)
// moves as a whole, shape kept: its members' kNN lists outside the unit form a pool, the tightest
// group of the pool in the map (the pool point with the most others within `group_radii` map
// radii) is where the lists agree, and the unit's centre lands beside the best-ranked pool point of
// that group, with a random offset of side `offset_radii` map radii. The map radius is the median
// distance from a point to its `map_neighbors`-th nearest map neighbour. A unit whose move would be
// longer than `max_move` x the RMS map spread stays put: long moves are what costs global structure
// (pair correlation), even with exact kNN lists.
//
// Each pass computes every move from the layout before it, with one RNG stream per unit, so the
// result does not depend on the thread count. Moves can cut other points off, so passes repeat
// until none moves or `max_passes` is reached. Map neighbours are searched in the 3^DIM cell block
// of a grid over Y (local_noise.hpp) with `cell_points` points per cell on average.
#ifndef NCVIS_PLUS_ORPHAN_REPAIR_HPP
#define NCVIS_PLUS_ORPHAN_REPAIR_HPP

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <pcg_random.hpp>
#include <vector>

#include "local_noise.hpp"

namespace ncvis::orphan_repair {

constexpr uint32_t NO_NEIGHBOR = UINT32_MAX;
constexpr uint64_t GRID_STREAM = 0x6f727068;  // "orph": the grid offsets' RNG stream

struct Params {
    size_t map_neighbors = 5;
    size_t max_unit = 4;
    float group_radii = 2.f;
    float offset_radii = 0.5f;
    float cell_points = 16.f;
    uint32_t max_passes = 8;
    float max_move = 0.f;         // units whose move is longer, in RMS map spread, stay put (0 = no limit)
    uint64_t seed = 0;
    int n_threads = 1;
};

struct Stats {
    uint32_t passes = 0;
    uint64_t moved_points = 0;  // over all passes
    uint64_t moved_units = 0;
};

template <size_t DIM>
inline float squared_distance(const float *Y, uint32_t i, uint32_t j) {
    float sum = 0;
    for (size_t c = 0; c < DIM; ++c) {
        const float d = Y[(size_t)i * DIM + c] - Y[(size_t)j * DIM + c];
        sum += d * d;
    }
    return sum;
}

// Map neighbours of every point: `nearest` [n_points, m] (NO_NEIGHBOR padded, nearest first) and
// the distance to the farthest one found (`radius`, 0 if none).
template <size_t DIM>
void map_neighbors(const local_noise::Grid<DIM> &grid, const float *Y, size_t n_points, size_t m,
                   int n_threads, std::vector<uint32_t> &nearest, std::vector<float> &radius) {
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1024)
    for (long long p = 0; p < (long long)n_points; ++p) {
        const uint32_t i = (uint32_t)p;
        uint32_t *ids = nearest.data() + (size_t)i * m;
        std::vector<float> best(m, 0.f);
        size_t found = 0;
        const local_noise::Block<DIM> block(grid, grid.coords.data() + (size_t)i * DIM);
        for (uint32_t u = 0; u < block.total; ++u) {
            const uint32_t j = grid.order[block.slot(u)];
            if (j == i) continue;
            const float d = squared_distance<DIM>(Y, i, j);
            if (found == m && d >= best[m - 1]) continue;
            size_t at = found < m ? found++ : m - 1;
            for (; at > 0 && best[at - 1] > d; --at) best[at] = best[at - 1], ids[at] = ids[at - 1];
            best[at] = d;
            ids[at] = j;
        }
        std::fill(ids + found, ids + m, NO_NEIGHBOR);
        radius[i] = found ? std::sqrt(best[found - 1]) : 0.f;
    }
}

inline bool in_list(const int64_t *row, size_t k, uint32_t j) {
    for (size_t r = 0; r < k; ++r) {
        if (row[r] == (int64_t)j) return true;
    }
    return false;
}

inline uint32_t find_root(std::vector<uint32_t> &parent, uint32_t i) {
    while (parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
}

// Components of the undirected link graph with at most `max_unit` points, as flat member lists
// (`unit_start` delimits them), ordered by their smallest member.
inline void cut_off_units(const int64_t *knn, size_t n_points, size_t k, const std::vector<uint32_t> &nearest,
                          size_t m, size_t max_unit, std::vector<uint32_t> &members,
                          std::vector<size_t> &unit_start) {
    std::vector<uint32_t> parent(n_points);
    std::iota(parent.begin(), parent.end(), 0u);
    for (uint32_t i = 0; i < n_points; ++i) {
        for (size_t s = 0; s < m; ++s) {
            const uint32_t j = nearest[(size_t)i * m + s];
            if (j == NO_NEIGHBOR || !in_list(knn + (size_t)i * k, k, j)) continue;
            const uint32_t ri = find_root(parent, i), rj = find_root(parent, j);
            if (ri != rj) parent[std::max(ri, rj)] = std::min(ri, rj);
        }
    }
    std::vector<uint32_t> root(n_points), size(n_points, 0);
    for (uint32_t i = 0; i < n_points; ++i) ++size[root[i] = find_root(parent, i)];
    // A root is its component's smallest member, so visiting points in order opens each unit at
    // its root and lists its members in order.
    std::vector<uint32_t> unit_of(n_points, NO_NEIGHBOR), next_slot;
    unit_start.assign(1, 0);
    for (uint32_t i = 0; i < n_points; ++i) {
        if (root[i] != i || size[i] > max_unit) continue;
        unit_of[i] = (uint32_t)next_slot.size();
        next_slot.push_back((uint32_t)unit_start.back());
        unit_start.push_back(unit_start.back() + size[i]);
    }
    members.resize(unit_start.back());
    for (uint32_t i = 0; i < n_points; ++i) {
        const uint32_t unit = unit_of[root[i]];
        if (unit != NO_NEIGHBOR) members[next_slot[unit]++] = i;
    }
}

// Where a unit's centre goes: beside the best-ranked point of the tightest group of its pool.
// Returns false when the pool is empty.
template <size_t DIM>
bool unit_target(const int64_t *knn, size_t k, const float *Y, const uint32_t *unit, size_t unit_size,
                 float group_diameter, std::vector<uint32_t> &pool, uint32_t &anchor) {
    pool.clear();
    for (size_t r = 0; r < k; ++r) {  // rank-major, so pool order is list rank order
        for (size_t u = 0; u < unit_size; ++u) {
            const uint32_t j = (uint32_t)knn[(size_t)unit[u] * k + r];
            if (std::find(unit, unit + unit_size, j) != unit + unit_size) continue;
            if (std::find(pool.begin(), pool.end(), j) == pool.end()) pool.push_back(j);
        }
    }
    if (pool.empty()) return false;
    const float diameter2 = group_diameter * group_diameter;
    size_t best = 0, best_count = 0;
    for (size_t p = 0; p < pool.size(); ++p) {
        size_t count = 0;
        for (size_t q = 0; q < pool.size(); ++q) count += squared_distance<DIM>(Y, pool[p], pool[q]) <= diameter2;
        if (count > best_count) best = p, best_count = count;
    }
    for (size_t p = 0; p <= best; ++p) {
        if (squared_distance<DIM>(Y, pool[p], pool[best]) <= diameter2) {
            anchor = pool[p];
            return true;
        }
    }
    return false;  // unreachable: pool[best] is within the diameter of itself
}

// Root mean square distance of the points from their centroid.
template <size_t DIM>
float rms_spread(const float *Y, size_t n_points) {
    double mean[DIM] = {}, squares = 0;
    for (size_t i = 0; i < n_points; ++i) {
        for (size_t c = 0; c < DIM; ++c) mean[c] += Y[i * DIM + c], squares += (double)Y[i * DIM + c] * Y[i * DIM + c];
    }
    for (size_t c = 0; c < DIM; ++c) squares -= mean[c] * mean[c] / n_points;
    return (float)std::sqrt(std::max(squares, 0.) / n_points);
}

template <size_t DIM>
Stats repair(const int64_t *knn, size_t n_points, size_t k, float *Y, const Params &params) {
    Stats stats;
    const size_t m = std::min(params.map_neighbors, n_points - 1);
    if (m == 0 || k == 0 || params.max_unit == 0) return stats;
    std::vector<uint32_t> nearest(n_points * m);
    std::vector<float> radius(n_points);
    std::vector<uint32_t> members;
    std::vector<size_t> unit_start;
    std::vector<float> shift;
    local_noise::Grid<DIM> grid;
    pcg32 grid_rng(params.seed, GRID_STREAM);

    for (uint32_t pass = 0; pass < params.max_passes; ++pass) {
        local_noise::rebuild(grid, Y, n_points, params.cell_points, grid_rng);
        map_neighbors(grid, Y, n_points, m, params.n_threads, nearest, radius);
        cut_off_units(knn, n_points, k, nearest, m, params.max_unit, members, unit_start);
        const size_t n_units = unit_start.size() - 1;
        if (n_units == 0) break;

        std::vector<float> radii(radius);
        std::nth_element(radii.begin(), radii.begin() + n_points / 2, radii.end());
        const float map_radius = radii[n_points / 2];
        const float group_diameter = params.group_radii * map_radius;
        const float offset_side = params.offset_radii * map_radius;
        const float max_move = params.max_move * rms_spread<DIM>(Y, n_points);
        const float max_move2 = max_move * max_move;

        shift.assign(n_units * DIM, 0.f);
        std::vector<uint8_t> moves(n_units, 0);
#pragma omp parallel num_threads(params.n_threads)
        {
            std::vector<uint32_t> pool;
#pragma omp for schedule(dynamic, 256)
            for (long long u = 0; u < (long long)n_units; ++u) {
                const uint32_t *unit = members.data() + unit_start[u];
                const size_t unit_size = unit_start[u + 1] - unit_start[u];
                uint32_t anchor;
                if (!unit_target<DIM>(knn, k, Y, unit, unit_size, group_diameter, pool, anchor)) continue;
                pcg32 rng(params.seed ^ ((uint64_t)pass << 32), (uint64_t)unit[0]);
                for (size_t c = 0; c < DIM; ++c) {
                    float centre = 0;
                    for (size_t s = 0; s < unit_size; ++s) centre += Y[(size_t)unit[s] * DIM + c];
                    const float offset = (std::ldexp((float)rng(), -32) - 0.5f) * offset_side;
                    shift[u * DIM + c] = Y[(size_t)anchor * DIM + c] + offset - centre / unit_size;
                }
                float move2 = 0;
                for (size_t c = 0; c < DIM; ++c) move2 += shift[u * DIM + c] * shift[u * DIM + c];
                if (max_move2 > 0 && move2 > max_move2) continue;
                moves[u] = 1;
            }
        }
        size_t moved_units = 0;
        for (size_t u = 0; u < n_units; ++u) {
            if (!moves[u]) continue;
            ++moved_units;
            stats.moved_points += unit_start[u + 1] - unit_start[u];
            for (size_t s = unit_start[u]; s < unit_start[u + 1]; ++s) {
                for (size_t c = 0; c < DIM; ++c) Y[(size_t)members[s] * DIM + c] += shift[u * DIM + c];
            }
        }
        stats.moved_units += moved_units;
        stats.passes = pass + 1;
        if (moved_units == 0) break;
    }
    return stats;
}

}  // namespace ncvis::orphan_repair

#endif  // NCVIS_PLUS_ORPHAN_REPAIR_HPP
