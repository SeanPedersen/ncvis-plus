# CLAUDE.md

NCVis+: fork of NCVis 1.5.13 (noise-contrastive 2D projection) with PCA init, retuned defaults, a
prefetching layout kernel with a global term (after AnchorMap's point LMC) and a local-noise final
phase, hub-downweighted edges and RINND kNN graphs. Python 3.11+ (uv); C++17 core via Cython.

## Commands
- Build and test on hartmut, not locally: `uv sync`, `uv run pytest` (48 tests), `uv run ruff check src tests`.
- After editing `csrc/` or `_core.pyx`: `uv sync --reinstall-package ncvis-plus`.

## Layout
- `csrc/ncvis.{hpp,cpp}`: `hnsw_knn`, `symmetrize` (kNN -> deduplicated undirected CSR, uint32 targets, one-sided edges weighted `one_sided` and normalized to mean 1), `optimize` (Hogwild NCE SGD on Y in place, an edge's step scaled by its weight; dispatches `optimize_dim<2|3|0>`, 0 = runtime dim).
- `csrc/global_term.hpp`: global term (2D/3D), run by all threads at the start of an epoch: sample points x 64 landmarks, gradient of 1 - corr(sqrt map distance, global rank of data distance), step normalized to `global_weight` x RMS map distance, then shared with graph neighbours (`global_mix`). Data side measured on X itself (no copy) in a 4-row block kernel with AVX2/AVX-512 `target_clones`; a sample is reused for `global_reuse` steps.
- `csrc/local_noise.hpp`: grid over Y and the 3^DIM cell block around a point, for the local phase (last `local_epochs`, 2D/3D only): a share `local_share` of the negatives comes from the block and the mixture density enters the NCE ratio.
- `src/ncvis_plus/_core.pyx`: thin bindings, GIL released. Validation lives in Python.
- `src/ncvis_plus/estimator.py`: `NCVisPlus`; orchestrates kNN -> init -> `_core.embed`.
- `knn.py` (RINND default, HNSW optional; cosine = row-normalized euclidean), `init.py` (PCA fitted on 20k rows by randomized block power iteration + small eigensolve, no SVD; projected without a centred copy of X), `kernel.py` (numpy Levenberg-Marquardt for (a, b), no scipy), `schedule.py` (cubic negative-sample ramp; per-epoch global weight, faded out before the local phase).
- `lib/`: vendored hnswlib and pcg-cpp headers, each with its own license.

## Gotchas
- Compiled with `-ffast-math`: `std::isinf` / `std::isnan` are unreliable. Use finite sentinels.
- The hot loop is latency-bound, not throughput-bound: (1) loading random negatives' rows (cross-core traffic), so negatives are drawn up front per edge and prefetched; (2) the sample-to-sample chain through `powf`/`expf`/divisions, so an edge's samples run in blocks of `SNAPSHOT_BLOCK` (8) sharing one snapshot of yi and Q. Keep both if you touch the loop. Wider SIMD (`-march`), write-intent prefetch and cross-edge lookahead were measured neutral or slower.
- Kernel experiments (variants, harness, hartmut results): `~/projects/playground/experiments/ncvis-kernel/`, results in `~/experiments/ncvis-kernel-20261117/results/` on hartmut.
- Output is deterministic only with `n_jobs=1` (Hogwild).
- Global term (AnchorMap learnings, experiments in `~/projects/playground/experiments/ncvis-anchormap/`, results in `~/experiments/ncvis-anchormap-20261210/results.jsonl` on hartmut): measure data distances in the full input space, not PCA (PCA-32 keeps only ~0.6 rank correlation with 512-d distances; this was the difference between global 0.22 and 0.32). The effect scales with the sampled share of points, so the sample grows with N (half the points, >= 65k). Sharing the step with graph neighbours (mix 0.9) is what keeps local quality; more smoothing hops, ending it early, PCA data sides and micro-batches (16k points) did not help. Steps contain OpenMP barriers: a busy core (foreign load on hartmut) slows them disproportionately, compare timings at 34 threads or with a control run.
- Orphans are mostly a convergence issue (100 epochs x 5 negatives beats 50 x 10 at equal cost) plus kNN hubs (one-sided edges at weight 0.5). Rank, UMAP-fuzzy and perplexity edge weights, skipping edges instead of scaling them, and exact or k = 30 graphs did not help.
- Local phase (issue #1): keep it short and last (10 epochs; starting earlier collapses local), keep the block centred on each point (fixed partitions such as k-means or grid cells let clusters grow into each other at borders), keep `local_share` < 1 (it divides by 1 - share; `-ffast-math` makes inf unsafe). Cell size must grow with N (`max(64, N / 2000)`). Exaggeration, a lambda ramp, early local noise and unweighted denser graphs did not help global structure; init scale and kernel tail trade local for global.
- Bit-identity checks against the experiment kernel need the exact same float expression order (`-ffast-math` reassociates).
- Benchmarks (README tables) come from drbench (`~/projects/projection-benchmark`): NCVis+ rows from `ncvis-plus-rinnd-default` on hartmut, means of 3 seeds (`~/experiments/projection-benchmark-ncvisglobal-20261210/results-ncvisglobal/`; cached RINND graph, build time charged); the 2f77016, t-SNE and NCVis rows from `~/experiments/projection-benchmark-fz8-20261117/` (jinaclip `results-scaling/`, dbpedia `results-fz8/`); AnchorMap rows from drbench's scaling report. Older experiment scripts live in `~/projects/playground/experiments/ncvis-tsne/`. After a kernel change: push, bump the rev in drbench's `pyproject.toml`, rerun those two variants.
