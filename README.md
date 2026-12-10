# NCVis+

2D projections with local structure above t-SNE FFT and global structure well above it, about 3×
faster than t-SNE FFT and using a third of its memory at 512k points. NCVis+ is a fork of [NCVis](https://github.com/stat-ml/ncvis) (Artemenkov & Panov, 2020).

Install from PyPI with Python 3.11 or later:

```bash
pip install ncvis-plus
```

Usage:

```python
from ncvis_plus import NCVisPlus

Y = NCVisPlus(random_state=0).fit_transform(X)
```

It keeps NCVis's noise-contrastive objective and changes seven things around it:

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
- **Orphan repair after the layout:** points cut off from their kNN neighbours in the map (alone,
  in small islands, or hanging on one wrong link) move back beside them, judged by the lists of a
  second, wider kNN search up to 200k points.

## Quality vs t-SNE

The measures:

- **local:** mean trustworthiness at k = 5, 15, 30.
- **global:** Spearman ρ between high-dimensional and 2D distances of 1M random point pairs.

Setup: mean of 2–3 seeds, 36 threads (i9-7980XE). Time and peak RAM are end to end, kNN graph
included. Methods that accept a precomputed graph use RINND: k = 90 for t-SNE, 15 for the others. Lance and AnchorMap build their own.

**`jinaclip-512-1m`, 512k points** (512-d image-text embeddings)

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | **0.980** | 0.336 | 31.4 s | 2.1 GB |
| lance | 0.975 | **0.480** | 43.7 s | 1.8 GB |
| NCVis+ 2f77016 (no global term) | 0.971 | 0.173 | 19.5 s | 1.8 GB |
| AnchorMap | 0.941 | 0.290 | 146 s | 9.0 GB |
| openTSNE FFT | 0.970 | 0.168 | 242 s | 4.2 GB |
| manifolds-rs t-SNE FFT | 0.968 | 0.188 | 73 s | 5.6 GB |
| NCVis 1.5.13 | 0.928 | 0.067 | 23 s | 1.8 GB |

**`dbpedia-512-100k`** (512-d OpenAI text embeddings)

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | **0.987** | **0.428** | 8.1 s | 0.92 GB |
| NCVis+ 2f77016 (no global term) | **0.987** | 0.284 | 3.6 s | 0.7 GB |
| openTSNE FFT | 0.984 | 0.278 | 79 s | 1.2 GB |
| manifolds-rs t-SNE FFT | 0.983 | 0.284 | 21 s | 1.4 GB |
| NCVis 1.5.13 | 0.963 | 0.234 | 3.9 s | 0.4 GB |

**`jinaclip-512-1m`, 100k points**

| method | local | global | time | peak RAM |
|---|---|---|---|---|
| **NCVis+** | **0.966** | 0.324 | 8.8 s | 0.9 GB |
| lance | 0.962 | **0.433** | 14.6 s | 0.5 GB |
| NCVis+ 2f77016 (no global term) | 0.961 | 0.177 | 4.2 s | 0.5 GB |
| AnchorMap | 0.929 | 0.320 | 45 s | 2.5 GB |
| openTSNE FFT | 0.958 | 0.202 | 83 s | 1.6 GB |
| manifolds-rs t-SNE FFT | 0.957 | 0.214 | 15 s | 1.6 GB |
| NCVis 1.5.13 | 0.922 | 0.109 | 4.4 s | 0.4 GB |

What the tables show:

- **Global structure:** lance is higher on jinaclip at 100k and 512k (0.433 and 0.480 vs
  0.324 and 0.336). AnchorMap is higher at 10k (0.369 vs 0.320). On dbpedia NCVis+ scores 0.43
  against t-SNE's 0.28 in the earlier runs.
- **Locally it is above both t-SNE implementations on jinaclip** (by 0.010 at 512k) and on dbpedia
  (0.987 vs 0.984), level with NCVis+ without the global term there.
- **Orphans** (none of a point's 5 nearest map neighbours among its 15 true neighbours) and
  **stranded points** (in a group of at most 4 with no such link to the rest of the map) on
  jinaclip: 2.1% / 0.6% at 10k, 4.1% / 2.1% at 100k, 9.5% / 9.3% at 512k. Lance scores
  1.3% / 0.5%, 3.7% / 2.8%, and 6.3% / 6.2% respectively. On dbpedia NCVis+ scores 1.1% / 1.1%
  in the earlier run; an earlier lance build scored 0.3% / 0.7%.
- **Cost at 512k:** 1.6× the time of NCVis+ 2f77016 and +0.2 GB; still more than 2× faster than
  manifolds-rs t-SNE and a third of its memory.

Caveats:

- **Provenance of the scores:** they come from a separate benchmark
  ([drbench](https://github.com/SeanPedersen/projection-benchmark)), and only two datasets have been tested so far.
- **Stock NCVis was run with `min_dist` 0.1 and on the same RINND graph,** not with its own HNSW search.
- **NCVis+ times were measured at a different time from the t-SNE times,** on the same host.
  During the current run one core of the host was busy with a foreign process; the global term's
  OpenMP barriers make it sensitive to that, so its times may be somewhat pessimistic.
- **NCVis+ rows:** jinaclip was rerun at ncvis-plus edc8f84 (implementation afcafe1); dbpedia is the earlier afcafe1 run. Lance is b7f88df. Each NCVis+ row uses drbench `ncvis-plus-rinnd-default`, mean of 3 seeds, on the cached RINND graph
  (its build time is included in the time column; the second search for the repair lists runs inside the fit). End-to-end times at 512k vary ~±10% between
  runs; the layout kernel alone varies <3%. The 2f77016 rows are the previous release (50 epochs,
  10 negatives, no global term) from the drbench scaling rerun.
- **How local is scored:** at 512k local is estimated on 10k fixed anchor points (ranks exact over all N).
  The refreshed jinaclip 100k scores use every point; the earlier NCVis+ dbpedia score uses 10k anchors.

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
| orphan repair after the layout (below) | orphans 26.7% → 6.8%, stranded 31.3% → 5.9%, local +0.003, global −0.004 |
| repair lists from a second search at k = 30 (up to 200k points) | orphans 6.8% → 4.1%, stranded 5.9% → 2.2%, local −0.0005, +0.7 s, +0.35 GB peak |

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

**Orphan repair** (after lance's stranded cleanup). A point links to those of its 5 nearest map
neighbours that are in its kNN list. After the layout three kinds of units move:

- **orphans:** points without links;
- **islands:** groups of 2–4 points linked only to each other (shape kept);
- **hangers:** points with one link whose other list members sit together in a group farther away.

An orphan or hanger takes its dependents along (points all of whose links lead into it), so a
move strands no one: moving lone orphans alone, as lance does, strands their neighbours, and on
our layouts (27% orphans at 100k before repair) that left more orphans, not fewer. A unit moves to
the nearest group of its kNN lists that holds at least a quarter of the tightest group's count; the
tightest group means longer moves, more global loss and more orphans left. Before moving, suspects
(no link, one link through a low-ranked list entry, island members) get their list replaced by
the exact 15 nearest among their list and its members' lists, which removes wrong entries that
fake a link. Up to 32 passes; later passes recompute only the points a move can affect. On cached
layouts, seed 0, local on 10k anchors (the 4138127 row is from the same seed's layout built on
another machine, whose unrepaired scores differ by < 0.001 and 0.3 points):

| data | repair | local | global | orphans | stranded |
|---|---|---|---|---|---|
| jinaclip 100k | none | 0.9626 | 0.3315 | 27.2% | 31.7% |
| | 4138127 (tightest group, cap 0.2, 8 passes) | 0.9635 | 0.3310 | 14.1% | 10.8% |
| | lance's pass, ported | 0.9591 | 0.3106 | 16.5% | 21.0% |
| | default | 0.9654 | 0.3272 | 6.8% | 6.0% |
| jinaclip 512k | none | 0.9737 | 0.3306 | 42.7% | 53.0% |
| | default | 0.9800 | 0.3288 | 9.6% | 9.4% |
| dbpedia 100k | none | 0.9847 | 0.4302 | 16.4% | 22.5% |
| | default | 0.9876 | 0.4292 | 3.3% | 4.4% |

More passes keep helping (512k orphans: 8 passes 17.6%, 32 passes 9.6%). A distance cap, or a
per-move check that the point's correlation with landmark distances does not drop, trade orphans
for global along the same curve and are off by default (`orphan_max_move`). The repair takes
1.2 s at 100k and 6 s at 512k (36 threads); the list check is ~40% of that and gains 0.4–0.6
points of orphans and stranded.

**The repair is limited by its lists.** With RINND's k = 15 lists (recall@15 ~0.89) a wrong entry
that happens to sit nearby hides an orphan. On dbpedia, orphans after the repair fall with the
recall of the lists alone (seed 0, same layout; local and global unchanged in every row):

| repair lists | recall@15 | orphans | stranded |
|---|---|---|---|
| RINND k = 15 (+ list check) | 0.895 | 3.3% | 4.4% |
| first 15 of RINND k = 20 | 0.957 | 1.6% | 1.9% |
| first 15 of RINND k = 30 | 0.977 | 1.0% | 0.9% |
| exact 15-NN | 1 | 0.6% | 0.2% |

So up to 200k points NCVis+ runs a second RINND search at k = 30 (`orphan_neighbors`) and repairs
with its first 15 columns; the list check then adds nothing and is skipped. The layout itself
keeps training on the k = 15 graph: training on the better lists costs local −0.002. At 512k the
wider lists cut orphans 9.6% → 6.3% too, but cost local −0.0006 and ~22% fit time, so they stay off
there. The raw layout is where the rest of the gap to lance lies (dbpedia: 16.6% orphans before
repair, lance 2.8%); epochs, negatives, a longer local phase, the kernel tail and a kNN-smoothed
init did not bring it below ~12.5%.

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
| `orphan_passes` | 32 | passes of the orphan repair (2D and 3D only); 0 turns it off |
| `orphan_unit` | 4 | largest island (or orphan with its dependents) that moves as a unit; 1 moves single points only |
| `orphan_max_move` | 0 | longest repair move, in RMS map spread; 0 = no limit. 0.2 keeps global within 0.001 of the unrepaired layout at the cost of about twice the orphans |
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
