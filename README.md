# NCVis+

2D projections with local structure above t-SNE FFT and global structure well above it, about 3×
faster than t-SNE FFT and using a third of its memory at 512k points.

NCVis+ is a fork of [NCVis](https://github.com/stat-ml/ncvis) (Artemenkov & Panov, 2020). It keeps NCVis's
noise-contrastive objective and changes seven things around it:

- **PCA initialization:** with random or spectral starts NCVis loses global structure as N grows.
- **Retuned defaults:** `min_dist` 0.001, learning rate 2, 100 epochs, one-sided kNN edges at half weight.
- **A global term** (after AnchorMap):
  each epoch, sampled points are pulled towards a map whose distances to 64 landmarks rank like
  their distances in the input space; the step is shared with the point's graph neighbours.
- **A faster layout kernel:** the random negative rows are prefetched, an edge's samples are applied
  in blocks of 8 instead of one by one, plus a cheaper kernel and RNG.
- **A local-noise final phase:** in the last 10 epochs most negatives come from the points around
  each point instead of from the whole data set.
- **RINND as the default kNN graph.**
- **Orphan repair after the layout:** points and groups of up to 4 points with no kNN neighbour
  among their nearest map neighbours move beside their kNN neighbours, unless that is a long move.

```python
from ncvis_plus import NCVisPlus

Y = NCVisPlus(random_state=0).fit_transform(X)
```

## Quality vs t-SNE

The measures:

- **local:** mean trustworthiness at k = 5, 15, 30.
- **global:** Spearman ρ between high-dimensional and 2D distances of 1M random point pairs.

Setup: mean of 2–3 seeds, 36 threads (i9-7980XE). Time and peak RAM are end to end, kNN graph
included. Every method gets a RINND graph: k = 90 for t-SNE, 15 for the others.

**`jinaclip-512-1m`, 512k points** (512-d image-text embeddings)

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | **0.977** | **0.338** | 26.6 s | 2.0 GB |
| NCVis+ 2f77016 (no global term) | 0.971 | 0.173 | 19.5 s | 1.8 GB |
| AnchorMap | 0.941 | 0.290 | 146 s | 9.0 GB |
| openTSNE FFT | 0.970 | 0.168 | 242 s | 4.2 GB |
| manifolds-rs t-SNE FFT | 0.968 | 0.188 | 73 s | 5.6 GB |
| NCVis 1.5.13 | 0.928 | 0.067 | 23 s | 1.8 GB |

**`dbpedia-512-100k`** (512-d OpenAI text embeddings)

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | 0.985 | **0.428** | 5.9 s | 0.55 GB |
| NCVis+ 2f77016 (no global term) | **0.987** | 0.284 | 3.6 s | 0.7 GB |
| openTSNE FFT | 0.984 | 0.278 | 79 s | 1.2 GB |
| manifolds-rs t-SNE FFT | 0.983 | 0.284 | 21 s | 1.4 GB |
| NCVis 1.5.13 | 0.963 | 0.234 | 3.9 s | 0.4 GB |

**`jinaclip-512-1m`, 100k points**

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | **0.964** | **0.326** | 6.1 s | 0.56 GB |
| NCVis+ 2f77016 (no global term) | 0.961 | 0.177 | 4.2 s | 0.5 GB |
| AnchorMap | 0.929 | 0.320 | 45 s | 2.5 GB |
| openTSNE FFT | 0.958 | 0.202 | 83 s | 1.6 GB |
| manifolds-rs t-SNE FFT | 0.957 | 0.214 | 15 s | 1.6 GB |
| NCVis 1.5.13 | 0.922 | 0.109 | 4.4 s | 0.4 GB |

What the tables show:

- **Global structure is the highest of all methods on all three data sets:** 0.33–0.34 on jinaclip
  against t-SNE's 0.19–0.21 and AnchorMap's 0.29–0.32, 0.43 on dbpedia against 0.28. At 10k
  jinaclip AnchorMap is higher (0.369 vs 0.326).
- **Locally it is above both t-SNE implementations on jinaclip** (by 0.007 at 512k) and above
  openTSNE on dbpedia (0.9849 vs 0.984), 0.002 below NCVis+ without the global term there.
- **Orphans** (none of a point's 5 nearest map neighbours among its 15 true neighbours) and
  **stranded points** (in a group of at most 4 with no such link to the rest of the map): at 512k
  16.9% and 14.6%, the fewest of all benchmarked methods (openTSNE 21.6% / 36.4%, AnchorMap
  29.5% / 47.7%; 2f77016: 51.6% / 62.7%). At 100k (14.2% / 10.8%) and 10k (9.9% / 7.3%) lance
  and openTSNE leave fewer orphans.
- **Cost at 512k:** 1.4× the time of NCVis+ 2f77016 and +0.2 GB; still about 3× faster than
  manifolds-rs t-SNE and a third of its memory.

Caveats:

- **Provenance of the scores:** they come from a separate benchmark
  ([drbench](https://github.com/SeanPedersen/projection-benchmark)), and only two datasets have been tested so far.
- **Stock NCVis was run with `min_dist` 0.1 and on the same RINND graph,** not with its own HNSW search.
- **NCVis+ times were measured at a different time from the t-SNE times,** on the same host.
  During the current run one core of the host was busy with a foreign process; the global term's
  OpenMP barriers make it sensitive to that, so its times may be somewhat pessimistic.
- **NCVis+ rows:** drbench `ncvis-plus-rinnd-default` at ncvis-plus 4138127, mean of 3 seeds, on the cached RINND graph
  (its build time is included in the time column). End-to-end times at 512k vary ~±10% between
  runs; the layout kernel alone varies <3%. The 2f77016 rows are the previous release (50 epochs,
  10 negatives, no global term) from the drbench scaling rerun.
- **How local is scored:** at 512k, and for NCVis+ at 100k, local is estimated on 10k fixed anchor
  points (ranks exact over all N). On stored t-SNE embeddings at 100k this matches exact scoring
  within 0.0005.

## What changed and why

The tuning was done on 100k subsets and checked at 512k. Measured, per change:

| change | effect at 100k (jinaclip) |
|---|---|
| PCA init, first axis scaled to std 10 | global 0.10 → 0.175, seed spread 0.03 → 0.003 |
| `min_dist` 0.1 → 0.001 | local +0.012, free |
| mean negatives per edge 5 → 10, learning rate 1 → 2 | local +0.012, ~1.5× layout time |
| prefetching the negatives' rows | layout 1.5× faster at 36 threads, identical updates |
| samples of an edge in blocks of 8 sharing one snapshot of the point and of Q | layout 1.4× faster; local −0.001 at equal settings |
| local-noise final phase (below) | local 0.944 → 0.961 (512k: 0.955 → 0.971), global unchanged, layout +11–16% |
| 100 epochs × 5 negatives instead of 50 × 10 | about equal cost, local up, a third fewer orphans |
| one-sided kNN edges at half weight | orphans −4 points, local −0.0005 |
| global term (below), data distances in the full input space | global 0.177 → 0.326, local up |
| orphan repair after the layout (below) | orphans 26.7% → 14.2%, stranded 31.3% → 10.8%, local +0.001, global unchanged |

The blocks remove a serial chain: with per-sample updates each sample waits for the previous
one's `powf`, `expf` and divisions. Layout time and quality at 36 threads, 3 seeds (jinaclip):

| kernel, mean negatives | 100k time | 100k local / global | 512k time | 512k local / global |
|---|---|---|---|---|
| per-sample, 10 | 2.91 s | 0.9450 / 0.1740 | 14.07 s | 0.9560 / 0.1745 |
| blocks of 8, 10 | 2.13 s | 0.9443 / 0.1747 | 10.33 s | 0.9548 / 0.1742 |
| blocks of 8, 13 | 2.72 s | 0.9472 / 0.1753 | 13.14 s | 0.9576 / 0.1745 |
| blocks of 8, 14 | 2.96 s | 0.9482 / 0.1754 | 14.05 s | 0.9586 / 0.1748 |

At the old kernel's time (`n_negative` 13–14) every score is equal or better. Peak RAM is
unchanged (192 MB for the layout at 512k).

**The local-noise final phase.** Uniform negatives almost never land in a small cluster. A
500-point cluster in 512k points gets about 0.1% of the draws, so the arrangement inside clusters
gets almost no repulsion. In the last 10 epochs, 99% of the negatives are drawn instead from the
3×3 grid cells around the source point (cells of max(64, N / 2000) points, rebuilt every epoch
with a random offset). The mixture's density enters the NCE ratio, so the objective learns to
tell a point's graph neighbours from points that are only close in 2D. Measured with the layout
harness (layout time, 36 threads, 3 seeds):

| data | local | recall@15 | global | layout time |
|---|---|---|---|---|
| jinaclip 100k | 0.9445 → 0.9609 | 0.141 → 0.190 | 0.1746 → 0.1754 | 2.18 → 2.42 s |
| dbpedia 100k | 0.9781 → 0.9870 | 0.170 → 0.232 | 0.2869 → 0.2831 | 1.72 → 2.12 s |
| jinaclip 512k | 0.9550 → 0.9715 | 0.105 → 0.139 | 0.1743 → 0.1749 | 10.18 → 11.85 s |

**The global term.** AnchorMap's ablations put almost all of its global gain on one term: the
correlation between √(map distance) and the global rank of the data distance, over sampled points
× 64 landmarks. NCVis+ runs it at the start of each epoch (except the local phase, before which it
fades out), on half the points (at least 65k: the effect scales with the sampled share). Each
point's step is normalised to `global_weight` × the RMS map distance and 90% of it is shared with
its graph neighbours, which is what keeps local quality. Data distances are measured on X itself
in a SIMD kernel (AVX2/AVX-512 picked at runtime), with no copy: PCA-32 distances keep only ~0.6
of the rank order of 512-d distances, and measuring on them stops global at 0.22 instead of 0.32.
More smoothing hops, ending the term early, smaller samples and rank, fuzzy or perplexity edge
weights did not help.

**Orphan repair.** A point is an orphan when none of its 5 nearest map neighbours is in its kNN
list; a group of up to 4 points linked only to each other is stranded. After the layout, each such
unit moves, shape kept, beside the best-ranked member of the tightest group of its kNN lists in
the map, over up to 8 passes (later moves can cut other points off). Long moves are what cost global
structure, with exact kNN lists as much as with RINND, so moves longer than 0.2× the RMS map
spread are skipped. On cached layouts, seed 0 (drbench scores, local on 10k anchors):

| data | orphan cap | local | global | orphans | stranded |
|---|---|---|---|---|---|
| jinaclip 100k | no repair | 0.9622 | 0.3315 | 26.9% | 31.6% |
| | 0.2 (default) | 0.9635 | 0.3310 | 14.1% | 10.8% |
| | none | 0.9663 | 0.3137 | 10.9% | 5.8% |
| dbpedia 100k | no repair | 0.9852 | 0.4304 | 16.4% | 22.2% |
| | 0.2 (default) | 0.9858 | 0.4300 | 7.2% | 7.0% |
| | none | 0.9880 | 0.4230 | 5.4% | 3.9% |
| dbpedia 10k | no repair | 0.9586 | 0.4356 | 6.5% | 9.2% |
| | 0.2 (default) | 0.9590 | 0.4351 | 4.7% | 5.6% |
| | none | 0.9646 | 0.4232 | 2.2% | 1.4% |

The repair takes 0.5 s at 100k on 8 threads. In the drbench runs (3 seeds, 36 threads) it gains
most at 512k: orphans 42.4% → 16.9%, stranded 52.6% → 14.6%, local 0.9735 → 0.9772, global
unchanged (0.338), +1.3 s. At 10k global drops 0.004 (0.330 → 0.326).

Details of the local phase matter (experiment log: [#1](https://github.com/SeanPedersen/ncvis-plus/issues/1)):

- **The neighbourhood must be centred on each point.** Fixed partitions, such as k-means on the 2D
  layout or plain grid cells, leave points at the borders without repulsion from the other side.
  Neighbouring cells then grow into each other, and local drops to 0.90–0.93.
- **The phase must be short and come last.** Starting it 15–50 epochs before the end costs local
  quality, because clusters still need uniform repulsion to separate.
- **The objective change is what helps, not less sampling noise.** Drawing the same local negatives
  but reweighting them to keep the uniform objective gains only +0.002.
- **The cell size has to grow with N:** 64-point cells are best at 100k but too small at 512k.

Tried and dropped:

- **More neighbours:** k = 90, unweighted, was worse on both axes, also before the local phase only.
- **Perplexity-weighted edges:** local −0.007 to −0.05.
- **Steeper negative-sample ramps:** within noise of the cubic ramp.
- **Moving only the edge's source point:** faster, but global drops to 0.12.
- **Reordering points for cache locality:** no gain at 100k or 512k.
- **NCVis's spectral init:** no better than random, and it costs time. It is removed.
- **For global structure (#2):** early exaggeration (global −0.014 to −0.046), a λ ramp, and local
  noise early in the run did not help. Larger init scales and lighter kernel tails trade local for
  global.
- **Other kernel tweaks:** write-intent prefetch, drawing negatives one or more edges ahead, and
  `-march=native` (AVX-512) were neutral or slower. Blocks of 16 or whole edges are at most 3%
  faster than 8 and lose more local quality.

## Parameters

| parameter | default | |
|---|---|---|
| `n_components` | 2 | |
| `n_neighbors` | 15 | kNN graph size |
| `n_epochs` | 100 | |
| `n_negative` | 5 | mean negative samples per edge (cubic ramp over epochs); the time/quality knob |
| `local_epochs` | 10 | final epochs with local noise (2D and 3D only); 0 turns the phase off |
| `local_share` | 0.99 | share of a local epoch's negatives drawn from the grid cells around each point (< 1) |
| `local_cell_points` | None | mean points per grid cell; None = max(64, N / 2000) |
| `one_sided_weight` | 0.5 | weight of a kNN edge that is not mutual (edge weights are normalised to mean 1) |
| `global_weight` | 0.07 | step of the global term (2D and 3D only), relative to the RMS map distance; 0 turns it off |
| `global_points`, `global_landmarks` | None, 64 | points sampled per global step (None = half of N, at least 65,536) and landmarks per step |
| `global_mix` | 0.9 | share of a point's global step passed on to its graph neighbours |
| `global_reuse`, `global_steps` | 4, 1 | epochs a sample is reused for; global steps per epoch |
| `global_dims` | None | measure data distances on PCA scores of this many dimensions instead of X (cheaper, worse) |
| `orphan_passes` | 8 | passes of the orphan repair (2D and 3D only); 0 turns it off |
| `orphan_unit` | 4 | largest group without links to the rest of the map that moves as a unit; 1 moves single orphans only |
| `orphan_max_move` | 0.2 | longest repair move, in RMS map spread; 0 = no limit (fewest orphans and higher local, but lower global) |
| `global_start`, `global_end`, `global_fade` | 0, None, 0.2 | share of the run where the term is on (None = until the local phase) and the share over which it fades out |
| `min_dist`, `spread` | 0.001, 1.0 | kernel shape via (a, b), as in UMAP; or pass `a`, `b` directly |
| `learning_rate` | 2.0 | |
| `init` | `"pca"` | `"pca"`, `"random"` or an array [n, n_components] |
| `init_scale` | 10.0 | std of the first init axis |
| `knn` | `"rinnd"` | `"rinnd"` or `"hnsw"` (bundled, M=16, ef_construction=200, ef=64); `knn_params` passes options |
| `metric` | `"euclidean"` | or `"cosine"` |
| `n_jobs` | -1 | all available cores |
| `random_state` | None | results are reproducible only with `n_jobs=1` (Hogwild SGD) |

`fit_transform(X, knn_indices=...)` takes a precomputed graph [n, k] without self-neighbours.

## Install and develop

```sh
uv sync                 # Python 3.11+; builds the C++ core (needs a C++17 compiler with OpenMP)
uv run pytest
uv run ruff check src tests
uv sync --reinstall-package ncvis-plus   # after editing csrc/ or _core.pyx
```

## License

MIT, like NCVis. The bundled hnswlib (Apache-2.0) and pcg-cpp (Apache-2.0 / MIT) keep their own licenses.
