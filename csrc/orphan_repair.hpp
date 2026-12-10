// Orphan repair after the layout (after lance's stranded cleanup): moves orphans, small islands and
// hangers back beside their kNN neighbours.
//
// A point links to those of its `map_neighbors` nearest map neighbours that are in its kNN list.
// - An orphan has no link; it moves beside its nearest list member inside the tightest group of
//   its list.
// - An island is a component of 2..`max_unit` points of the undirected link graph (its members link
//   only to each other); it moves as a unit, shape kept, to the median of the tightest group of its
//   members' joint lists outside the island.
// - A hanger has 1..`max_hanger_links` links, and the tightest group of its list (diameter
//   `hanger_group_radii`) holds at least `hanger_share` of the list, none of its linked points and
//   lies more than `hanger_far_radii` away; it moves there like an orphan.
// The tightest group of a pool is the pool point with the most others within `group_radii` map
// radii, and those others; its target is their coordinate-wise median. The map radius is the
// median distance from a point to its `map_neighbors`-th nearest map neighbour, measured once.
//
// With the data X, suspects (no link, one link through a list rank >= `trusted_ranks`, or island
// members) get their list verified once: replaced by the exact k nearest (squared L2 on X) among
// their original list and its members' original lists. Approximate lists hide orphans behind a
// wrong entry that happens to be a map neighbour.
//
// Moves longer than `max_move` x the RMS map spread are skipped (0 = no limit). Each pass computes
// every move from the layout before it, with one RNG stream per unit, so the result does not
// depend on the thread count; passes repeat until none moves or `max_passes` is reached. Map
// neighbours are searched in the 3^DIM cell block of a grid over Y (local_noise.hpp) with
// `cell_points` points per cell on average.
#ifndef NCVIS_PLUS_ORPHAN_REPAIR_HPP
#define NCVIS_PLUS_ORPHAN_REPAIR_HPP

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <pcg_random.hpp>
#include <utility>
#include <vector>

#include "local_noise.hpp"

// Data-side distances (dense rows over all features) are built for the widest SIMD the CPU has.
#ifndef NCVIS_SIMD_CLONES
#if defined(__GNUC__) && defined(__x86_64__)
#define NCVIS_SIMD_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define NCVIS_SIMD_CLONES
#endif
#endif

namespace ncvis::orphan_repair {

constexpr uint32_t NO_NEIGHBOR = UINT32_MAX;
constexpr uint8_t NO_LINK = UINT8_MAX;
constexpr uint64_t GRID_STREAM = 0x6f727068;  // "orph": the grid offsets' RNG stream

struct Params {
    size_t map_neighbors = 5;
    size_t max_unit = 4;              // largest island (1 = no islands)
    float group_radii = 2.f;          // group diameter, in map radii
    float offset_radii = 1.f;         // side of the random landing square of islands, in map radii
    float anchor_offset_radii = 0.5f; // the same around the list member a single point lands beside
    float cell_points = 16.f;
    uint32_t max_passes = 8;
    uint8_t trusted_ranks = 5;        // a single link through a list rank below this is trusted
    uint8_t max_hanger_links = 1;     // 0 = no hangers
    float hanger_share = 0.5f;
    float hanger_group_radii = 4.f;
    float hanger_far_radii = 3.f;
    float max_move = 0.f;             // longest move, in RMS map spread (0 = no limit)
    float group_share = 1.f;          // targets: nearest group with this share of the tightest one's count
    const float *X = nullptr;         // data [n_points, n_features] for the list check (nullptr: none)
    size_t n_features = 0;
    uint64_t seed = 0;
    int n_threads = 1;
};

struct Stats {
    uint32_t passes = 0;
    uint64_t moved_points = 0;    // over all passes
    uint64_t moved_units = 0;
    uint64_t checked_points = 0;  // lists replaced by the exact 2-hop k nearest
};

enum class UnitKind : uint8_t { ORPHAN, ISLAND, HANGER };

template <size_t DIM>
inline float squared_distance(const float *Y, uint32_t i, uint32_t j) {
    float sum = 0;
    for (size_t c = 0; c < DIM; ++c) {
        const float d = Y[(size_t)i * DIM + c] - Y[(size_t)j * DIM + c];
        sum += d * d;
    }
    return sum;
}

template <size_t DIM>
inline float squared_distance_to(const float *Y, uint32_t i, const float *point) {
    float sum = 0;
    for (size_t c = 0; c < DIM; ++c) {
        const float d = Y[(size_t)i * DIM + c] - point[c];
        sum += d * d;
    }
    return sum;
}

// Per point: its map-neighbour radius, its links (map neighbours in its list, nearest first,
// NO_NEIGHBOR padded) and the best list rank among them (NO_LINK if none).
struct Links {
    size_t m = 0;
    std::vector<uint8_t> count, best_rank;
    std::vector<uint32_t> targets;
    std::vector<float> radius;

    Links(size_t n_points, size_t map_neighbors)
        : m(map_neighbors), count(n_points), best_rank(n_points), targets(n_points * map_neighbors),
          radius(n_points) {}
};

inline void link_row(const std::vector<uint32_t> &lists, size_t k, const std::vector<uint32_t> &nearest,
                     uint32_t i, Links &links) {
    const size_t m = links.m;
    const uint32_t *list = lists.data() + (size_t)i * k;
    uint32_t *targets = links.targets.data() + (size_t)i * m;
    links.count[i] = 0;
    links.best_rank[i] = NO_LINK;
    for (size_t s = 0; s < m; ++s) {
        const uint32_t j = nearest[(size_t)i * m + s];
        if (j == NO_NEIGHBOR) break;
        const uint32_t *found = std::find(list, list + k, j);
        if (found == list + k) continue;
        targets[links.count[i]++] = j;
        links.best_rank[i] = std::min<uint8_t>(links.best_rank[i], (uint8_t)(found - list));
    }
    std::fill(targets + links.count[i], targets + m, NO_NEIGHBOR);
}

// Map neighbours of `rows` (nearest first, NO_NEIGHBOR padded) into `nearest` [n_points, m], the
// distance to the farthest one found into links.radius, and their links.
template <size_t DIM>
void update_rows(const local_noise::Grid<DIM> &grid, const float *Y, const std::vector<uint32_t> &rows,
                 const std::vector<uint32_t> &lists, size_t k, int n_threads, std::vector<uint32_t> &nearest,
                 Links &links) {
    const size_t m = links.m;
#pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1024)
    for (long long r = 0; r < (long long)rows.size(); ++r) {
        const uint32_t i = rows[r];
        uint32_t *ids = nearest.data() + (size_t)i * m;
        float best[UINT8_MAX];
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
        links.radius[i] = found ? std::sqrt(best[found - 1]) : 0.f;
        link_row(lists, k, nearest, i, links);
    }
}

// Links of `rows` from their current map neighbours.
inline void relink_rows(const std::vector<uint32_t> &rows, const std::vector<uint32_t> &lists, size_t k,
                        const std::vector<uint32_t> &nearest, int n_threads, Links &links) {
#pragma omp parallel for num_threads(n_threads) schedule(static)
    for (long long r = 0; r < (long long)rows.size(); ++r) link_row(lists, k, nearest, rows[r], links);
}

// Marks the points of the cell block around `cell` whose map-neighbour radius reaches `position`:
// a point moving from or to there can change only their nearest map neighbours.
template <size_t DIM>
void mark_reached(const local_noise::Grid<DIM> &grid, const uint16_t *cell,
                  const float *position, const float *Y, const Links &links, std::vector<uint8_t> &dirty) {
    const local_noise::Block<DIM> block(grid, cell);
    for (uint32_t u = 0; u < block.total; ++u) {
        const uint32_t j = grid.order[block.slot(u)];
        const float reach = links.radius[j];
        if (squared_distance_to<DIM>(Y, j, position) <= reach * reach) __atomic_store_n(&dirty[j], 1, __ATOMIC_RELAXED);
    }
}

NCVIS_SIMD_CLONES static float data_distance(const float *a, const float *b, size_t n_features) {
    float sum = 0;
    for (size_t t = 0; t < n_features; ++t) {
        const float d = a[t] - b[t];
        sum += d * d;
    }
    return sum;
}

// Replaces each suspect's list by the exact k nearest (squared L2 on X, ties by index) among its
// original list and its list members' original lists.
inline void verify_lists(const float *X, size_t n_features, const std::vector<uint32_t> &original,
                         std::vector<uint32_t> &lists, size_t k, const std::vector<uint32_t> &suspects,
                         int n_threads) {
#pragma omp parallel num_threads(n_threads)
    {
        std::vector<uint32_t> candidates;
        std::vector<std::pair<float, uint32_t>> scored;
#pragma omp for schedule(dynamic, 64)
        for (long long s = 0; s < (long long)suspects.size(); ++s) {
            const uint32_t i = suspects[s];
            const uint32_t *row = original.data() + (size_t)i * k;
            candidates.assign(row, row + k);
            for (size_t r = 0; r < k; ++r) {
                const uint32_t *hop = original.data() + (size_t)row[r] * k;
                candidates.insert(candidates.end(), hop, hop + k);
            }
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
            scored.clear();
            const float *xi = X + (size_t)i * n_features;
            for (const uint32_t j : candidates) {
                if (j != i) scored.emplace_back(data_distance(xi, X + (size_t)j * n_features, n_features), j);
            }
            const size_t keep = std::min(k, scored.size());
            std::partial_sort(scored.begin(), scored.begin() + keep, scored.end());
            uint32_t *out = lists.data() + (size_t)i * k;  // only this suspect's row: no race
            for (size_t r = 0; r < keep; ++r) out[r] = scored[r].second;
        }
    }
}

// The tightest group of `pool`: the pool point (`seed`) with the most others closer than
// `diameter`, and those others; `median` is their coordinate-wise median.
template <size_t DIM>
struct Group {
    float median[DIM];
    size_t size = 0;
    uint32_t seed = NO_NEIGHBOR;
    float limit = 0;  // squared diameter

    bool holds(const float *Y, uint32_t j) const { return squared_distance<DIM>(Y, j, seed) < limit; }
};

// The target group of `pool` for a unit centred at `centre`: among the pool points with at least
// `share` x the most others closer than `diameter`, the one nearest `centre` (`seed`), and those
// others; `median` is their coordinate-wise median. share 1 = lance's tightest group.
template <size_t DIM>
Group<DIM> target_group(const float *Y, const std::vector<uint32_t> &pool, float diameter, float share,
                        const float *centre, std::vector<uint32_t> &counts, std::vector<float> &values) {
    Group<DIM> group;
    group.limit = diameter * diameter;
    counts.assign(pool.size(), 0);
    for (size_t a = 0; a < pool.size(); ++a) {
        for (const uint32_t b : pool) counts[a] += squared_distance<DIM>(Y, b, pool[a]) < group.limit;
        group.size = std::max<size_t>(group.size, counts[a]);
    }
    const float min_count = share * group.size;
    size_t best = 0;
    float best_distance2 = 0;
    bool found = false;
    for (size_t a = 0; a < pool.size(); ++a) {
        if (counts[a] < min_count) continue;
        const float distance2 = share < 1 ? squared_distance_to<DIM>(Y, pool[a], centre) : 0.f;
        if (found && distance2 >= best_distance2) continue;  // share 1: the first (best-ranked) tightest
        best = a, best_distance2 = distance2, found = true;
    }
    group.seed = pool[best];
    group.size = counts[best];
    for (size_t c = 0; c < DIM; ++c) {
        values.clear();
        for (const uint32_t b : pool) {
            if (group.holds(Y, b)) values.push_back(Y[(size_t)b * DIM + c]);
        }
        std::nth_element(values.begin(), values.begin() + values.size() / 2, values.end());
        group.median[c] = values[values.size() / 2];
    }
    return group;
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

// Points linking to each point (CSR: `in_start` delimits `in_links`).
inline void reverse_links(const Links &links, std::vector<size_t> &in_start, std::vector<uint32_t> &in_links) {
    const size_t n_points = links.count.size();
    in_start.assign(n_points + 1, 0);
    for (size_t i = 0; i < n_points; ++i) {
        for (size_t s = 0; s < links.count[i]; ++s) ++in_start[links.targets[i * links.m + s] + 1];
    }
    std::partial_sum(in_start.begin(), in_start.end(), in_start.begin());
    in_links.resize(in_start.back());
    std::vector<size_t> next(in_start.begin(), in_start.end() - 1);
    for (uint32_t i = 0; i < n_points; ++i) {
        for (size_t s = 0; s < links.count[i]; ++s) in_links[next[links.targets[(size_t)i * links.m + s]]++] = i;
    }
}

// The link component of `i` (links in either direction) into `component`; false once it would
// exceed `max_size` points.
inline bool small_component(const Links &links, const std::vector<size_t> &in_start, const std::vector<uint32_t> &in_links,
                            uint32_t i, size_t max_size, std::vector<uint32_t> &component) {
    component.assign(1, i);
    auto visit = [&](uint32_t j) {
        if (std::find(component.begin(), component.end(), j) != component.end()) return true;
        if (component.size() == max_size) return false;
        component.push_back(j);
        return true;
    };
    for (size_t at = 0; at < component.size(); ++at) {
        const uint32_t p = component[at];
        for (size_t s = 0; s < links.count[p]; ++s) {
            if (!visit(links.targets[(size_t)p * links.m + s])) return false;
        }
        for (size_t e = in_start[p]; e < in_start[p + 1]; ++e) {
            if (!visit(in_links[e])) return false;
        }
    }
    return true;
}

// Components of 2..`max_unit` points of the undirected link graph, as flat member lists
// (`start` delimits them, members ascending), ordered by their smallest member.
inline void find_islands(const Links &links, const std::vector<size_t> &in_start, const std::vector<uint32_t> &in_links,
                         size_t max_unit, int n_threads, std::vector<uint32_t> &members, std::vector<size_t> &start) {
    const size_t n_points = links.count.size();
    members.clear();
    start.assign(1, 0);
    if (max_unit < 2) return;
    std::vector<uint8_t> is_root(n_points, 0);  // smallest member of an island
#pragma omp parallel num_threads(n_threads)
    {
        std::vector<uint32_t> component;
#pragma omp for schedule(dynamic, 4096)
        for (long long p = 0; p < (long long)n_points; ++p) {
            const uint32_t i = (uint32_t)p;
            if (links.count[i] == 0 && in_start[i] == in_start[i + 1]) continue;
            if (!small_component(links, in_start, in_links, i, max_unit, component)) continue;
            is_root[i] = *std::min_element(component.begin(), component.end()) == i;
        }
    }
    std::vector<uint32_t> component;
    for (uint32_t i = 0; i < n_points; ++i) {
        if (!is_root[i]) continue;
        small_component(links, in_start, in_links, i, max_unit, component);
        std::sort(component.begin(), component.end());
        members.insert(members.end(), component.begin(), component.end());
        start.push_back(members.size());
    }
}

// Moving units of a pass: islands first, then orphans and hanger candidates outside islands, each
// with its dependents (points all of whose links lead into the unit), so a move strands no one.
struct Units {
    std::vector<uint32_t> members;
    std::vector<size_t> start;
    std::vector<UnitKind> kinds;
};

// `root` and its dependents, appended to `unit`; false when they exceed `max_unit` points or reach
// a point already in a unit. A hanger root keeps its own link outside.
inline bool with_dependents(const Links &links, const std::vector<size_t> &in_start,
                            const std::vector<uint32_t> &in_links, const std::vector<uint8_t> &taken,
                            uint32_t root, size_t max_unit, std::vector<uint32_t> &unit) {
    unit.assign(1, root);
    for (size_t at = 0; at < unit.size(); ++at) {
        for (size_t e = in_start[unit[at]]; e < in_start[unit[at] + 1]; ++e) {
            const uint32_t j = in_links[e];
            if (std::find(unit.begin(), unit.end(), j) != unit.end()) continue;
            const uint32_t *targets = links.targets.data() + (size_t)j * links.m;
            const bool dependent = std::all_of(targets, targets + links.count[j], [&](uint32_t t) {
                return std::find(unit.begin(), unit.end(), t) != unit.end();
            });
            if (!dependent) continue;
            if (taken[j] || unit.size() == max_unit) return false;
            unit.push_back(j);
        }
    }
    return true;
}

inline void collect_units(const Links &links, const Params &params, Units &units) {
    std::vector<size_t> in_start;
    std::vector<uint32_t> in_links;
    reverse_links(links, in_start, in_links);
    find_islands(links, in_start, in_links, params.max_unit, params.n_threads, units.members, units.start);
    units.kinds.assign(units.start.size() - 1, UnitKind::ISLAND);
    const size_t n_points = links.count.size();
    std::vector<uint8_t> taken(n_points, 0);
    for (const uint32_t i : units.members) taken[i] = 1;
    std::vector<uint32_t> roots;
    for (uint32_t i = 0; i < n_points; ++i) {
        if (!taken[i] && links.count[i] <= params.max_hanger_links) roots.push_back(i);
    }
    // Closures in parallel against the islands only, accepted in root order: a closure reaching a
    // point taken by an earlier one is dropped, as in a serial sweep.
    const size_t max_unit = std::max<size_t>(params.max_unit, 1);
    std::vector<uint32_t> closures(roots.size() * max_unit);
    std::vector<uint32_t> sizes(roots.size(), 0);
#pragma omp parallel num_threads(params.n_threads)
    {
        std::vector<uint32_t> unit;
#pragma omp for schedule(dynamic, 1024)
        for (long long r = 0; r < (long long)roots.size(); ++r) {
            if (!with_dependents(links, in_start, in_links, taken, roots[r], max_unit, unit)) continue;
            std::copy(unit.begin(), unit.end(), closures.begin() + r * max_unit);
            sizes[r] = (uint32_t)unit.size();
        }
    }
    for (size_t r = 0; r < roots.size(); ++r) {
        const uint32_t *unit = closures.data() + r * max_unit;
        if (sizes[r] == 0 || std::any_of(unit, unit + sizes[r], [&](uint32_t j) { return taken[j] != 0; })) continue;
        for (size_t s = 0; s < sizes[r]; ++s) taken[unit[s]] = 1;
        units.members.insert(units.members.end(), unit, unit + sizes[r]);
        units.start.push_back(units.members.size());
        units.kinds.push_back(links.count[roots[r]] == 0 ? UnitKind::ORPHAN : UnitKind::HANGER);
    }
}

// Where a unit's centre goes; false when it stays.
template <size_t DIM>
bool unit_target(const std::vector<uint32_t> &lists, size_t k, const float *Y, const Links &links,
                 const uint32_t *unit, size_t unit_size, UnitKind kind, float map_radius, const Params &params,
                 const float *centre, std::vector<uint32_t> &pool, std::vector<uint32_t> &counts,
                 std::vector<float> &values, float *target, float &offset_side) {
    pool.clear();
    for (size_t u = 0; u < unit_size; ++u) {
        for (size_t r = 0; r < k; ++r) {
            const uint32_t j = lists[(size_t)unit[u] * k + r];
            if (std::find(unit, unit + unit_size, j) != unit + unit_size) continue;
            if (std::find(pool.begin(), pool.end(), j) == pool.end()) pool.push_back(j);
        }
    }
    if (pool.empty()) return false;
    const bool hanger = kind == UnitKind::HANGER;
    const float reach = (hanger ? params.hanger_group_radii : params.group_radii) * map_radius;
    const Group<DIM> group = target_group<DIM>(Y, pool, reach, hanger ? 1.f : params.group_share, centre, counts, values);
    if (hanger) {
        const uint32_t i = unit[0];
        if (group.size < params.hanger_share * pool.size()) return false;
        for (size_t s = 0; s < links.count[i]; ++s) {
            if (group.holds(Y, links.targets[(size_t)i * links.m + s])) return false;
        }
        const float far = params.hanger_far_radii * map_radius;
        if (squared_distance_to<DIM>(Y, i, group.median) <= far * far) return false;
    }
    std::copy_n(group.median, DIM, target);
    offset_side = params.offset_radii * map_radius;
    if (unit_size > 1) return true;
    // A single point lands beside its nearest list member within reach of the group's median.
    for (size_t r = 0; r < k; ++r) {
        const uint32_t j = lists[(size_t)unit[0] * k + r];
        if (squared_distance_to<DIM>(Y, j, group.median) >= reach * reach) continue;
        std::copy_n(Y + (size_t)j * DIM, DIM, target);
        offset_side = params.anchor_offset_radii * map_radius;
        break;
    }
    return true;
}

// Unverified points that are suspects (no link, one link through an untrusted rank, island
// members); marks them verified.
inline std::vector<uint32_t> take_suspects(const Links &links, const Params &params, std::vector<uint8_t> &verified) {
    const size_t n_points = links.count.size();
    std::vector<uint8_t> suspect(n_points);
    for (size_t i = 0; i < n_points; ++i) {
        suspect[i] = links.count[i] == 0 || (links.count[i] == 1 && links.best_rank[i] >= params.trusted_ranks);
    }
    std::vector<size_t> in_start, start;
    std::vector<uint32_t> in_links, members;
    reverse_links(links, in_start, in_links);
    find_islands(links, in_start, in_links, params.max_unit, params.n_threads, members, start);
    for (const uint32_t i : members) suspect[i] = 1;
    std::vector<uint32_t> suspects;
    for (uint32_t i = 0; i < n_points; ++i) {
        if (!suspect[i] || verified[i]) continue;
        verified[i] = 1;
        suspects.push_back(i);
    }
    return suspects;
}

// Marks every point of `unit` and the points whose map-neighbour radius reaches its position (may
// run concurrently: marks are relaxed atomic stores).
template <size_t DIM>
void mark_unit(const local_noise::Grid<DIM> &grid, const float *Y, const Links &links, const uint32_t *unit,
               size_t unit_size, std::vector<uint8_t> &dirty) {
    for (size_t s = 0; s < unit_size; ++s) {
        const uint32_t i = unit[s];
        mark_reached<DIM>(grid, grid.coords.data() + (size_t)i * DIM, Y + (size_t)i * DIM, Y, links, dirty);
        __atomic_store_n(&dirty[i], 1, __ATOMIC_RELAXED);
    }
}

template <size_t DIM>
Stats repair(const int64_t *knn, size_t n_points, size_t k, float *Y, const Params &params) {
    Stats stats;
    const size_t m = std::min(params.map_neighbors, n_points - 1);
    if (m == 0 || m >= UINT8_MAX || k == 0 || k > NO_LINK) return stats;
    const std::vector<uint32_t> original(knn, knn + n_points * k);
    std::vector<uint32_t> lists(original);
    std::vector<uint8_t> verified(params.X ? n_points : 0, 0), dirty(n_points);
    std::vector<uint32_t> nearest(n_points * m), rows(n_points);
    std::iota(rows.begin(), rows.end(), 0u);
    Links links(n_points, m);
    Units units;
    std::vector<float> shift;
    local_noise::Grid<DIM> grid;
    pcg32 grid_rng(params.seed, GRID_STREAM);

    // Later passes recompute only the moved points and those whose map-neighbour radius reaches a
    // moved point's old or new position.
    local_noise::rebuild(grid, Y, n_points, params.cell_points, grid_rng);
    update_rows<DIM>(grid, Y, rows, lists, k, params.n_threads, nearest, links);
    std::vector<float> radii(links.radius);
    std::nth_element(radii.begin(), radii.begin() + n_points / 2, radii.end());
    const float map_radius = radii[n_points / 2];
    const float max_move = params.max_move * rms_spread<DIM>(Y, n_points);
    if (map_radius <= 0) return stats;

    for (uint32_t pass = 0; pass < params.max_passes; ++pass) {
        if (params.X) {
            const std::vector<uint32_t> suspects = take_suspects(links, params, verified);
            if (!suspects.empty()) {
                verify_lists(params.X, params.n_features, original, lists, k, suspects, params.n_threads);
                stats.checked_points += suspects.size();
                relink_rows(suspects, lists, k, nearest, params.n_threads, links);
            }
        }
        collect_units(links, params, units);
        const size_t n_units = units.kinds.size();
        if (n_units == 0) break;

        shift.assign(n_units * DIM, 0.f);
        std::vector<uint8_t> moves(n_units, 0);
#pragma omp parallel num_threads(params.n_threads)
        {
            std::vector<uint32_t> pool, counts;
            std::vector<float> values;
#pragma omp for schedule(dynamic, 256)
            for (long long u = 0; u < (long long)n_units; ++u) {
                const uint32_t *unit = units.members.data() + units.start[u];
                const size_t unit_size = units.start[u + 1] - units.start[u];
                float centre[DIM] = {};
                for (size_t s = 0; s < unit_size; ++s) {
                    for (size_t c = 0; c < DIM; ++c) centre[c] += Y[(size_t)unit[s] * DIM + c] / unit_size;
                }
                float target[DIM], offset_side;
                if (!unit_target<DIM>(lists, k, Y, links, unit, unit_size, units.kinds[u], map_radius, params,
                                      centre, pool, counts, values, target, offset_side)) continue;
                pcg32 rng(params.seed ^ ((uint64_t)pass << 32), (uint64_t)unit[0]);
                float move2 = 0;
                for (size_t c = 0; c < DIM; ++c) {
                    const float offset = (std::ldexp((float)rng(), -32) - 0.5f) * offset_side;
                    const float step = target[c] + offset - centre[c];
                    shift[u * DIM + c] = step;
                    move2 += step * step;
                }
                if (max_move > 0 && move2 > max_move * max_move) continue;
                moves[u] = 1;
            }
        }
        std::vector<uint32_t> moved;
        for (uint32_t u = 0; u < n_units; ++u) {
            if (!moves[u]) continue;
            moved.push_back(u);
            stats.moved_points += units.start[u + 1] - units.start[u];
        }
        stats.moved_units += moved.size();
        stats.passes = pass + 1;
        if (moved.empty()) break;
        const bool last = pass + 1 == params.max_passes;
        std::fill(dirty.begin(), dirty.end(), 0);
        // Marks around the old positions first, then the moves (units are disjoint: no races).
#pragma omp parallel for num_threads(params.n_threads) schedule(dynamic, 256)
        for (long long r = 0; r < (long long)moved.size(); ++r) {
            const uint32_t u = moved[r];
            const uint32_t *unit = units.members.data() + units.start[u];
            const size_t unit_size = units.start[u + 1] - units.start[u];
            if (!last) mark_unit<DIM>(grid, Y, links, unit, unit_size, dirty);
        }
#pragma omp parallel for num_threads(params.n_threads) schedule(static)
        for (long long r = 0; r < (long long)moved.size(); ++r) {
            const uint32_t u = moved[r];
            for (size_t s = units.start[u]; s < units.start[u + 1]; ++s) {
                for (size_t c = 0; c < DIM; ++c) Y[(size_t)units.members[s] * DIM + c] += shift[u * DIM + c];
            }
        }
        if (last) break;

        local_noise::rebuild(grid, Y, n_points, params.cell_points, grid_rng);
#pragma omp parallel for num_threads(params.n_threads) schedule(dynamic, 256)
        for (long long r = 0; r < (long long)moved.size(); ++r) {
            const uint32_t u = moved[r];
            mark_unit<DIM>(grid, Y, links, units.members.data() + units.start[u], units.start[u + 1] - units.start[u], dirty);
        }
        rows.clear();
        for (uint32_t i = 0; i < n_points; ++i) {
            if (dirty[i]) rows.push_back(i);
        }
        update_rows<DIM>(grid, Y, rows, lists, k, params.n_threads, nearest, links);
    }
    return stats;
}

}  // namespace ncvis::orphan_repair

#endif  // NCVIS_PLUS_ORPHAN_REPAIR_HPP
