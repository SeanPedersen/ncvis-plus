// Global term of the layout: AnchorMap's point-level LMC (Gildenblat & Pahnke, "Dimensionality
// reduction with strong global structure preservation", 2026), adapted to Hogwild NCE.
//
// A step samples `points` points and `landmarks` landmarks and raises the Pearson correlation
// between A = sqrt(map distance) and B = the global rank of the data distance over all sampled
// pairs (the rank is an empirical CDF built once from the first sample). Only the sampled points
// get a gradient. It is normalized so the sampled points move `weight` times the RMS map distance
// between sampled pairs, then smoothed along the kNN graph (a share `mix` of each point's step is
// the mean of its neighbours' steps) so neighbourhoods move together instead of single points
// leaving them. A sample (and its data side B) is kept for `reuse` consecutive steps.
//
// Every thread of the enclosing parallel region must call step(): it uses orphaned omp for /
// single constructs with their barriers. Compiled for 2D and 3D layouts only.
#ifndef NCVIS_PLUS_GLOBAL_TERM_HPP
#define NCVIS_PLUS_GLOBAL_TERM_HPP

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <pcg_random.hpp>

#include "ncvis.hpp"

namespace ncvis::global_term {

constexpr uint32_t RANK_BINS = 4096;
constexpr size_t RANK_SAMPLE = 1 << 18;   // B values the CDF is built from
constexpr float DIST_EPS = 1e-6f;
constexpr float MIN_DIST = 1e-5f;         // pairs closer than this on the map get no gradient
constexpr size_t SUMS = 6;                // sa, sb, saa, sbb, sab, sum of map d2
constexpr size_t ROW_BLOCK = 4;           // sampled rows that share each load of landmark data

// The data side is a small dense distance block (rows x landmarks over all features): built for
// the widest SIMD the CPU has, as the rest of the library is compiled for baseline x86-64.
#ifndef NCVIS_SIMD_CLONES
#if defined(__GNUC__) && defined(__x86_64__)
#define NCVIS_SIMD_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define NCVIS_SIMD_CLONES
#endif
#endif

// Squared distances from ROW_BLOCK data rows to every landmark (columns = landmark data
// transposed, [D][L]) into out [ROW_BLOCK][L].
NCVIS_SIMD_CLONES static void block_distances(const float *const *rows, const float *columns,
                                              size_t D, size_t L, float *out) {
    float *out0 = out, *out1 = out + L, *out2 = out + 2 * L, *out3 = out + 3 * L;
    std::fill(out, out + ROW_BLOCK * L, 0.f);
    for (size_t t = 0; t < D; ++t) {
        const float *column = columns + t * L;
        const float x0 = rows[0][t], x1 = rows[1][t], x2 = rows[2][t], x3 = rows[3][t];
        for (size_t l = 0; l < L; ++l) {
            const float c = column[l];
            const float d0 = x0 - c, d1 = x1 - c, d2 = x2 - c, d3 = x3 - c;
            out0[l] += d0 * d0;
            out1[l] += d1 * d1;
            out2[l] += d2 * d2;
            out3[l] += d3 * d3;
        }
    }
}

template <size_t DIM>
class Term {
    static_assert(DIM == 2 || DIM == 3, "the global term is compiled for 2D and 3D layouts");

   public:
    Term(const float *data, size_t data_dim, size_t n_points, uint32_t points, uint32_t landmarks,
         uint32_t reuse, uint64_t seed, int n_threads)
        : data_(data), data_dim_(data_dim), n_points_(n_points), points_(points),
          landmarks_(landmarks), reuse_(std::max<uint32_t>(reuse, 1)),
          rng_(seed, GLOBAL_STREAM), sampled_(points),
          landmark_ids_(landmarks), landmark_data_(data_dim * landmarks),
          landmark_y_(DIM * landmarks), A_((size_t)points * landmarks),
          B_((size_t)points * landmarks), grad_((size_t)points * DIM),
          shift_(n_points * DIM, 0.f), partial_((size_t)n_threads * SUMS) {}

    void step(float *Y, const Graph &graph, float weight, float mix) {
        const size_t L = landmarks_, D = data_dim_;
        const bool fresh = calls_ % reuse_ == 0;
#pragma omp single
        {
            if (fresh) {
                for (auto &i : sampled_) i = below(n_points_);
                for (auto &l : landmark_ids_) l = below(n_points_);
                for (size_t l = 0; l < L; ++l) {
                    for (size_t t = 0; t < D; ++t) landmark_data_[t * L + l] = data_[(size_t)landmark_ids_[l] * D + t];
                }
            }
            for (size_t l = 0; l < L; ++l) {
                for (size_t c = 0; c < DIM; ++c) landmark_y_[l * DIM + c] = Y[(size_t)landmark_ids_[l] * DIM + c];
            }
        }
        const bool ranked = !rank_cdf_.empty();
        double sums[SUMS] = {};
        std::vector<float> data_d2(ROW_BLOCK * L);
        const long long n_blocks = (long long)((points_ + ROW_BLOCK - 1) / ROW_BLOCK);
#pragma omp for schedule(static) nowait
        for (long long block = 0; block < n_blocks; ++block) {
            const size_t first = (size_t)block * ROW_BLOCK;
            const size_t count = std::min(ROW_BLOCK, points_ - first);
            if (fresh) {
                const float *rows[ROW_BLOCK];
                for (size_t r = 0; r < ROW_BLOCK; ++r) {
                    rows[r] = data_ + (size_t)sampled_[first + std::min(r, count - 1)] * D;
                }
                block_distances(rows, landmark_data_.data(), D, L, data_d2.data());
            }
            for (size_t r = 0; r < count; ++r) {
                const size_t q = first + r, i = sampled_[q];
                float *Aq = &A_[q * L], *Bq = &B_[q * L];
                for (size_t l = 0; l < L; ++l) {
                    const float d2 = map_d2(Y + i * DIM, &landmark_y_[l * DIM]);
                    const float av = std::sqrt(std::sqrt(d2) + DIST_EPS);
                    float bv = Bq[l];
                    if (fresh) {
                        bv = std::sqrt(std::sqrt(data_d2[r * L + l]) + DIST_EPS);
                        if (ranked) bv = rank(bv);
                    }
                    Aq[l] = av;
                    Bq[l] = bv;
                    sums[0] += av;
                    sums[1] += bv;
                    sums[2] += av * av;
                    sums[3] += bv * bv;
                    sums[4] += av * bv;
                    sums[5] += d2;
                }
            }
        }
        std::copy(sums, sums + SUMS, partial_.data() + (size_t)omp_get_thread_num() * SUMS);
#pragma omp barrier
#pragma omp single
        {
            if (!ranked) build_rank_cdf();
            reduce_sums();
        }
        const double pairs = (double)points_ * L;
        const float mean_a = (float)(total_[0] / pairs), mean_b = (float)(total_[1] / pairs);
        const float norm_a = (float)std::sqrt(std::max(total_[2] - total_[0] * total_[0] / pairs, 0.0)) + 1e-12f;
        const float norm_b = (float)std::sqrt(std::max(total_[3] - total_[1] * total_[1] / pairs, 0.0)) + 1e-12f;
        const float corr = (float)((total_[4] - total_[0] * total_[1] / pairs) / ((double)norm_a * norm_b));
        // d(1 - corr)/dA = -((B - mean_b) / norm_b - corr (A - mean_a) / norm_a) / norm_a;
        // dA/dy_i = (y_i - y_l) / (2 A d) with A^2 = d + eps.
#pragma omp for schedule(static)
        for (long long q = 0; q < (long long)points_; ++q) {
            const size_t i = sampled_[q];
            const float *Aq = &A_[(size_t)q * L], *Bq = &B_[(size_t)q * L];
            float g[DIM] = {};
            for (size_t l = 0; l < L; ++l) {
                const float av = Aq[l], d = av * av - DIST_EPS;
                if (d < MIN_DIST) continue;
                const float dloss_da = -((Bq[l] - mean_b) / norm_b - corr * (av - mean_a) / norm_a) / norm_a;
                const float coef = dloss_da / (2 * av * d);
                for (size_t c = 0; c < DIM; ++c) g[c] += coef * (Y[i * DIM + c] - landmark_y_[l * DIM + c]);
            }
            std::copy(g, g + DIM, &grad_[(size_t)q * DIM]);
        }
#pragma omp single
        {
            double grad_sq = 0;
            for (float v : grad_) grad_sq += (double)v * v;
            const double grad_rms = std::sqrt(grad_sq / points_) + 1e-30;
            const double map_rms = std::sqrt(total_[5] / pairs);
            const float scale = (float)(weight * map_rms / grad_rms);
            for (size_t q = 0; q < points_; ++q) {
                const size_t i = sampled_[q];
                for (size_t c = 0; c < DIM; ++c) shift_[i * DIM + c] -= scale * grad_[q * DIM + c];
            }
        }
        const size_t *offsets = graph.offsets.data();
        const uint32_t *targets = graph.targets.data();
#pragma omp for schedule(static)
        for (long long i = 0; i < (long long)n_points_; ++i) {
            const size_t degree = offsets[i + 1] - offsets[i];
            float neighbour_sum[DIM] = {};
            for (size_t e = offsets[i]; e < offsets[i + 1]; ++e) {
                for (size_t c = 0; c < DIM; ++c) neighbour_sum[c] += shift_[(size_t)targets[e] * DIM + c];
            }
            const float neighbour_share = degree ? mix / degree : 0.f;
            const float own_share = degree ? 1 - mix : 1.f;
            for (size_t c = 0; c < DIM; ++c) {
                Y[i * DIM + c] += own_share * shift_[i * DIM + c] + neighbour_share * neighbour_sum[c];
            }
        }
#pragma omp single
        {
            for (size_t q = 0; q < points_; ++q) {
                for (size_t c = 0; c < DIM; ++c) shift_[(size_t)sampled_[q] * DIM + c] = 0.f;
            }
            ++calls_;
        }
    }

   private:
    static constexpr uint64_t GLOBAL_STREAM = (1u << 20) + 1;

    uint32_t below(size_t n) { return (uint32_t)(((uint64_t)rng_() * n) >> 32); }

    float map_d2(const float *yi, const float *yl) const {
        float d2 = 0.f;
        for (size_t c = 0; c < DIM; ++c) {
            const float diff = yi[c] - yl[c];
            d2 += diff * diff;
        }
        return d2;
    }

    float rank(float b) const {
        const float u = std::min(std::max((b - rank_low_) * rank_inv_width_, 0.f), (float)(RANK_BINS - 1) - 1e-3f);
        const uint32_t j = (uint32_t)u;
        const float f = u - (float)j;
        return rank_cdf_[j] + f * (rank_cdf_[j + 1] - rank_cdf_[j]);
    }

    // Random point-landmark pairs follow one fixed distribution, so the rank of B among all
    // pairs is its CDF: built once from a strided sample of the first step's B values.
    void build_rank_cdf() {
        const size_t stride = std::max<size_t>(1, B_.size() / RANK_SAMPLE);
        std::vector<float> sample;
        for (size_t e = 0; e < B_.size(); e += stride) sample.push_back(B_[e]);
        std::sort(sample.begin(), sample.end());
        rank_low_ = sample.front();
        const float high = sample[(size_t)(0.9999 * (sample.size() - 1))];
        rank_inv_width_ = high > rank_low_ ? (float)(RANK_BINS - 1) / (high - rank_low_) : 0.f;
        rank_cdf_.resize(RANK_BINS);
        for (uint32_t j = 0; j < RANK_BINS; ++j) {
            const float b = rank_low_ + (high - rank_low_) * (float)j / (float)(RANK_BINS - 1);
            rank_cdf_[j] = (float)(std::upper_bound(sample.begin(), sample.end(), b) - sample.begin()) / sample.size();
        }
        std::fill(partial_.begin(), partial_.end(), 0.0);
        const size_t L = landmarks_;
        for (size_t q = 0; q < points_; ++q) {
            for (size_t l = 0; l < L; ++l) {
                float &bv = B_[q * L + l];
                const float av = A_[q * L + l];
                bv = rank(bv);
                partial_[0] += av;
                partial_[1] += bv;
                partial_[2] += av * av;
                partial_[3] += bv * bv;
                partial_[4] += av * bv;
                partial_[5] += (av * av - DIST_EPS) * (av * av - DIST_EPS);
            }
        }
    }

    void reduce_sums() {
        std::fill(std::begin(total_), std::end(total_), 0.0);
        for (size_t t = 0; t < partial_.size() / SUMS; ++t) {
            for (size_t s = 0; s < SUMS; ++s) total_[s] += partial_[t * SUMS + s];
        }
    }

    const float *data_;
    size_t data_dim_, n_points_;
    size_t points_, landmarks_;
    uint32_t reuse_, calls_ = 0;
    pcg32 rng_;
    std::vector<uint32_t> sampled_, landmark_ids_;
    std::vector<float> landmark_data_, landmark_y_, A_, B_, grad_, shift_;
    std::vector<double> partial_;
    double total_[SUMS] = {};
    std::vector<float> rank_cdf_;
    float rank_low_ = 0.f, rank_inv_width_ = 0.f;
};

}  // namespace ncvis::global_term

#endif  // NCVIS_PLUS_GLOBAL_TERM_HPP
