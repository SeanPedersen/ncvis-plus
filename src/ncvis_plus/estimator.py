"""NCVisPlus: the scikit-learn style estimator. kNN graph -> initial layout -> NCE layout.

Defaults (tuned on 512-d text and image embeddings, 100k-512k points, against t-SNE FFT):
- kNN: RINND with k = 15. More neighbours, unweighted, made the layout worse; perplexity-style
  or UMAP fuzzy edge weights on k = 15 did too.
- Edge weights: a one-sided kNN edge weighs half a mutual one. In 512-d embeddings most edges are
  one-sided and point to hubs (in-degree up to ~600 at 100k), which at full weight pull unrelated
  points together. Orphans -4 points, local -0.0005.
- init: PCA scaled to std 10 on the first axis. Smaller scales lose global structure, larger ones
  (30+) keep the layout too close to PCA and lose local structure.
- min_dist 0.001 (stock NCVis via drbench: 0.1) and learning rate 2: both raise local quality at
  no cost.
- 100 epochs, on average 5 negatives per edge: about the cost of 50 x 10 with higher local quality
  and a third fewer orphans. Negatives are the knob that trades time for local quality.
- Global term (2D/3D, global_term.hpp): AnchorMap's point-level correlation term against distances
  in the full input space (PCA-32 distances keep only ~0.6 of their rank order on 512-d
  embeddings), its step shared with the graph neighbours, faded out before the local phase.
  Pair Spearman 0.17 -> 0.32 on jinaclip at 100k with local quality up, not down.
- Local phase (2D/3D): in the last 10 epochs 99% of the negatives come from the grid cells around
  the source point (cells of max(64, N / 2000) points), the mixture density in the NCE ratio.
  Starting it earlier, or a fixed partition (k-means / grid cells), breaks the separation between
  clusters.
- Orphan repair (2D/3D, orphan_repair.hpp, after lance's stranded cleanup): after the layout,
  orphans (no kNN neighbour among their 5 nearest map neighbours), islands of up to 4 points linked
  only to each other and hangers move beside the nearest group of their kNN lists that holds at
  least a quarter of the tightest one's count, an orphan or hanger together with the points that
  depend on it alone, up to 32 passes. The repair is limited by the recall of its lists: up to
  200k points it gets a second, wider kNN search (k = 30, recall@15 ~0.98 instead of ~0.89) and
  uses its first 15 columns; the layout keeps training on the k = 15 graph (training on the
  higher-recall lists costs local -0.002). Above 200k, and with `orphan_neighbors` <= k, the
  training lists are used and suspects' lists are checked against their exact 2-hop neighbours
  on X. dbpedia 100k: orphans 3.2% -> 1.0%, stranded 4.4% -> 0.8%, local and global unchanged,
  +1 s. At 512k the wider lists also cut orphans (9.6% -> 6.3%) but cost local -0.0006 and ~22%
  fit time, so they stay off there.
"""

import os

import numpy as np

from ncvis_plus import _core
from ncvis_plus.init import init_from_projection, pca_projection, random_init
from ncvis_plus.kernel import find_ab
from ncvis_plus.knn import BACKENDS, knn_graph, prepare
from ncvis_plus.schedule import global_plan, noise_plan

INITS = ("pca", "random")
LEARNING_RATE_Q = 1.0
MIN_POINTS = 3
SEED_BITS = 32
LOCAL_DIMS = (2, 3)
MIN_CELL_POINTS = 64
AUTO_CELLS = 2000  # auto cell size: N / AUTO_CELLS points, at least MIN_CELL_POINTS (best at 100k-512k)
# Auto global sample: a point's mean global step scales with the sampled share, so the sample
# grows with N (half the points, at least MIN_GLOBAL_POINTS).
MIN_GLOBAL_POINTS = 65_536
# Orphan repair: a point is cut off when none of its ORPHAN_MAP_NEIGHBORS nearest map neighbours
# is in its kNN list (drbench's orphan definition with k = 15). Target group diameter and an
# island's landing offset in median map-neighbour radii. Targets: the nearest group with at least
# ORPHAN_GROUP_SHARE of the tightest group's count (1 = the tightest, as lance: longer moves, more
# global loss and more orphans left).
ORPHAN_MAP_NEIGHBORS = 5
ORPHAN_GROUP_RADII = 2.0
ORPHAN_OFFSET_RADII = 1.0
ORPHAN_CELL_POINTS = 16.0
ORPHAN_HANGER_LINKS = 1
ORPHAN_GROUP_SHARE = 0.25
AUTO_GLOBAL_SHARE = 0.5
# Largest N that gets the wider kNN search for the repair lists (see the module docstring).
ORPHAN_LISTS_MAX_POINTS = 200_000


class NCVisPlus:
    def __init__(
        self,
        n_components: int = 2,
        *,
        n_neighbors: int = 15,
        n_epochs: int = 100,
        n_negative: float = 5,
        local_epochs: int = 10,
        local_share: float = 0.99,
        local_cell_points: float | None = None,
        one_sided_weight: float = 0.5,
        global_weight: float = 0.07,
        global_dims: int | None = None,
        global_steps: int = 1,
        global_reuse: int = 4,
        global_points: int | None = None,
        global_landmarks: int = 64,
        global_mix: float = 0.9,
        global_start: float = 0.0,
        global_end: float | None = None,
        global_fade: float = 0.2,
        orphan_passes: int = 32,
        orphan_unit: int = 4,
        orphan_max_move: float = 0.0,
        orphan_neighbors: int = 30,
        min_dist: float = 0.001,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        learning_rate: float = 2.0,
        init: str | np.ndarray = "pca",
        init_scale: float = 10.0,
        knn: str = "rinnd",
        knn_params: dict | None = None,
        metric: str = "euclidean",
        n_jobs: int = -1,
        random_state: int | None = None,
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.n_epochs = n_epochs
        self.n_negative = n_negative
        self.local_epochs = local_epochs
        self.local_share = local_share
        self.local_cell_points = local_cell_points
        self.one_sided_weight = one_sided_weight
        self.global_weight = global_weight
        self.global_dims = global_dims
        self.global_steps = global_steps
        self.global_reuse = global_reuse
        self.global_points = global_points
        self.global_landmarks = global_landmarks
        self.global_mix = global_mix
        self.global_start = global_start
        self.global_end = global_end
        self.global_fade = global_fade
        self.orphan_passes = orphan_passes
        self.orphan_unit = orphan_unit
        self.orphan_max_move = orphan_max_move
        self.orphan_neighbors = orphan_neighbors
        self.min_dist = min_dist
        self.spread = spread
        self.a = a
        self.b = b
        self.learning_rate = learning_rate
        self.init = init
        self.init_scale = init_scale
        self.knn = knn
        self.knn_params = knn_params
        self.metric = metric
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: np.ndarray, knn_indices: np.ndarray | None = None) -> "NCVisPlus":
        self.embedding_ = self.fit_transform(X, knn_indices)
        return self

    def fit_transform(self, X: np.ndarray, knn_indices: np.ndarray | None = None) -> np.ndarray:
        """Embed X [n_points, n_features]. `knn_indices` [n_points, k] (without the point itself)
        skips the kNN search; X is then used for the PCA init and the global term."""
        X = prepare(X, self.metric)
        self._check(X)
        n_threads = _threads(self.n_jobs)
        seed = _seed(self.random_state)
        k = min(self.n_neighbors, len(X) - 1)
        knn = (_checked_knn(knn_indices, len(X)) if knn_indices is not None
               else knn_graph(X, k, self.knn, n_threads, seed, self.knn_params))
        global_data, projection = self._global_data(X, seed)
        Y = self._initial_layout(X, seed, projection)
        a, b = (self.a, self.b) if self.a is not None else find_ab(self.spread, self.min_dist)
        local_phase = self._local_phase(len(X))
        _core.embed(knn, Y, a, b, self.learning_rate, LEARNING_RATE_Q,
                    noise_plan(self.n_epochs, self.n_negative), seed, n_threads,
                    *local_phase, self.one_sided_weight,
                    global_data, self._global_plan(local_phase[0]), self.global_steps,
                    self._global_points(len(X)), self.global_landmarks, self.global_mix,
                    self.global_reuse)
        self.orphan_repair_ = self._repair_orphans(knn, Y, X, seed, n_threads)
        self.embedding_ = Y
        return Y

    def _repair_orphans(self, knn: np.ndarray, Y: np.ndarray, X: np.ndarray, seed: int,
                        n_threads: int) -> dict[str, int]:
        """Move points cut off from their kNN neighbours in the map back beside them (2D/3D)."""
        if self.orphan_passes == 0 or self.n_components not in LOCAL_DIMS:
            return {"passes": 0, "moved_points": 0, "moved_units": 0, "checked_points": 0}
        lists, check_data = self._repair_lists(knn, X, seed, n_threads)
        passes, moved_points, moved_units, checked_points = _core.repair_orphans(
            lists, Y, ORPHAN_MAP_NEIGHBORS, self.orphan_unit, ORPHAN_GROUP_RADII, ORPHAN_OFFSET_RADII,
            ORPHAN_CELL_POINTS, self.orphan_passes, self.orphan_max_move, seed, n_threads, check_data,
            ORPHAN_HANGER_LINKS, ORPHAN_GROUP_SHARE)
        return {"passes": passes, "moved_points": moved_points, "moved_units": moved_units,
                "checked_points": checked_points}

    def _repair_lists(self, knn: np.ndarray, X: np.ndarray, seed: int,
                      n_threads: int) -> tuple[np.ndarray, np.ndarray | None]:
        """(kNN lists for the repair, data for the 2-hop list check or None). Up to
        ORPHAN_LISTS_MAX_POINTS: the first k columns of a wider search, which needs no check."""
        k = knn.shape[1]
        width = min(self.orphan_neighbors, len(X) - 1)
        if width <= k or len(X) > ORPHAN_LISTS_MAX_POINTS:
            return knn, X
        wide = knn_graph(X, width, self.knn, n_threads, seed, self.knn_params)
        return np.ascontiguousarray(wide[:, :k]), None

    def _local_phase(self, n_points: int) -> tuple[int, float, float]:
        """(epochs, share, cell points) of the local phase; no epochs outside 2D/3D."""
        epochs = min(self.local_epochs, self.n_epochs) if self.n_components in LOCAL_DIMS else 0
        cell_points = (self.local_cell_points if self.local_cell_points is not None
                       else max(MIN_CELL_POINTS, n_points / AUTO_CELLS))
        return epochs, self.local_share, cell_points

    def _global_on(self) -> bool:
        return self.global_weight > 0 and self.n_components in LOCAL_DIMS

    def _global_data(self, X: np.ndarray, seed: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """(rows the global term measures data distances on, PCA scores reusable for the init).
        global_dims=None measures on X itself, which costs no memory."""
        if not self._global_on():
            return None, None
        if self.global_dims is None or self.global_dims >= X.shape[1]:
            return X, None
        projection = pca_projection(X, max(self.global_dims, self.n_components), seed)
        return projection, projection

    def _global_points(self, n_points: int) -> int:
        if self.global_points is not None:
            return min(self.global_points, n_points)
        return min(max(MIN_GLOBAL_POINTS, int(n_points * AUTO_GLOBAL_SHARE)), n_points)

    def _global_plan(self, local_epochs: int) -> np.ndarray | None:
        """Per-epoch weights of the global term; by default it fades out before the local phase."""
        if not self._global_on():
            return None
        end = self.global_end if self.global_end is not None else 1 - local_epochs / self.n_epochs
        return global_plan(self.n_epochs, self.global_weight, self.global_start, end, self.global_fade)

    def _initial_layout(self, X: np.ndarray, seed: int, projection: np.ndarray | None) -> np.ndarray:
        if isinstance(self.init, np.ndarray):
            if self.init.shape != (len(X), self.n_components):
                raise ValueError(f"init must have shape {(len(X), self.n_components)}, got {self.init.shape}")
            return np.array(self.init, dtype=np.float32, order="C")
        if self.init == "pca":
            if projection is None:
                projection = pca_projection(X, self.n_components, seed)
            return init_from_projection(projection, self.n_components, self.init_scale, seed)
        return random_init(len(X), self.n_components, self.init_scale, seed)

    def _check(self, X: np.ndarray) -> None:
        if X.ndim != 2 or len(X) < MIN_POINTS:
            raise ValueError(f"X must be 2-d with at least {MIN_POINTS} rows, got shape {X.shape}")
        if self.n_components < 1 or self.n_neighbors < 1:
            raise ValueError("n_components and n_neighbors must be at least 1")
        if (self.a is None) != (self.b is None):
            raise ValueError("give both a and b, or neither")
        if not isinstance(self.init, np.ndarray) and self.init not in INITS:
            raise ValueError(f"init must be one of {INITS} or an array, got {self.init!r}")
        if self.local_epochs < 0 or not 0 <= self.local_share < 1:
            raise ValueError("need local_epochs >= 0 and 0 <= local_share < 1")
        if self.local_cell_points is not None and self.local_cell_points < 1:
            raise ValueError(f"local_cell_points must be at least 1, got {self.local_cell_points}")
        if self.one_sided_weight <= 0:
            raise ValueError(f"one_sided_weight must be positive, got {self.one_sided_weight}")
        if self.global_weight < 0 or not 0 <= self.global_mix <= 1:
            raise ValueError("need global_weight >= 0 and 0 <= global_mix <= 1")
        if min(self.global_steps, self.global_reuse, self.global_landmarks) < 1:
            raise ValueError("global_steps, global_reuse and global_landmarks must be at least 1")
        if self.global_points is not None and self.global_points < 1:
            raise ValueError(f"global_points must be None or at least 1, got {self.global_points}")
        if self.global_dims is not None and self.global_dims < 1:
            raise ValueError(f"global_dims must be None or at least 1, got {self.global_dims}")
        if self.orphan_passes < 0 or self.orphan_unit < 1:
            raise ValueError("need orphan_passes >= 0 and orphan_unit >= 1")
        if self.orphan_neighbors < 0:
            raise ValueError(f"orphan_neighbors must be at least 0, got {self.orphan_neighbors}")
        if self.orphan_max_move < 0:
            raise ValueError(f"orphan_max_move must be at least 0, got {self.orphan_max_move}")
        if self.knn not in BACKENDS:
            raise ValueError(f"knn must be one of {BACKENDS}, got {self.knn!r}")


def _checked_knn(knn_indices: np.ndarray, n_points: int) -> np.ndarray:
    knn = np.ascontiguousarray(knn_indices, dtype=np.int64)
    if knn.ndim != 2 or len(knn) != n_points:
        raise ValueError(f"knn_indices must have shape ({n_points}, k), got {knn.shape}")
    if knn.size and (knn.min() < 0 or knn.max() >= n_points):
        raise ValueError("knn_indices contains indices outside [0, n_points)")
    return knn


def _threads(n_jobs: int) -> int:
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return available if n_jobs < 1 else n_jobs


def _seed(random_state: int | None) -> int:
    if random_state is not None:
        return int(random_state) % (1 << SEED_BITS)
    return int(np.random.SeedSequence().generate_state(1)[0])
