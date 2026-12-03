"""Task distribution: start states, train/test split, and exact per-start optima.

The start pool is fixed a priori as

    S = { x : measured, 0.5 <= f(x) <= 1.0 }

"functional, but no better than wild type".  S is split 70/30 into disjoint
train and test sets with a fixed seed, so no policy is ever evaluated on a
start it trained on.

For every (start, tau) we compute by breadth-first search over the viable
subgraph the exact best fitness attainable within the horizon,

    f*(s, tau, H) = max { f(x) : x reachable from s by a viable path of
                                 length <= H }

which turns a raw fitness number into a normalised score

    score(s) = (F_best(s) - f(s)) / (f*(s) - f(s))  in [0, 1]

so starts of very different quality can be averaged.  This denominator is only
available because the four-site landscape is fully enumerated; it separates
"the search failed" from "nothing better was reachable".
"""
from __future__ import annotations

import json

import numpy as np

from src import config as C
from src.envs.landscape import GB1Landscape

START_F_LO, START_F_HI = 0.5, 1.0
SPLIT_SEED = 20251202
TRAIN_FRACTION = 0.7
HORIZON = 8
THRESHOLDS = (0.01, 0.1, 0.25, 0.5)

TASKS_NPZ = C.DATA_DIR / "tasks.npz"


def start_pool(land: GB1Landscape) -> np.ndarray:
    sel = land.measured & (land.fitness >= START_F_LO) & (land.fitness <= START_F_HI)
    return np.flatnonzero(sel)


def split_pool(pool: np.ndarray):
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(pool.size)
    n_train = int(round(TRAIN_FRACTION * pool.size))
    return np.sort(pool[perm[:n_train]]), np.sort(pool[perm[n_train:]])


def best_reachable(land: GB1Landscape, start: int, threshold: float, horizon: int,
                   viable: np.ndarray | None = None,
                   visited: np.ndarray | None = None) -> float:
    """Exact max fitness over variants reachable from `start` by a viable path
    of at most `horizon` single substitutions.

    `viable` and `visited` are optional scratch buffers so that a sweep over
    many starts does not reallocate two 160k arrays per call.
    """
    if viable is None:
        viable = land.viable_nodes(threshold)
    if visited is None:
        visited = np.zeros(C.N_VARIANTS, dtype=bool)
    if not viable[start]:
        return -np.inf

    touched = [np.array([start], dtype=np.int64)]
    visited[start] = True
    frontier = touched[0]
    best = float(land.f_safe(start))
    try:
        for _ in range(horizon):
            nxt = land.neighbours[frontier].ravel().astype(np.int64)
            nxt = nxt[viable[nxt] & ~visited[nxt]]
            if nxt.size == 0:
                break
            nxt = np.unique(nxt)
            visited[nxt] = True
            touched.append(nxt)
            best = max(best, float(land.f_safe(nxt).max()))
            frontier = nxt
    finally:
        for block in touched:  # restore the scratch buffer
            visited[block] = False
    return best


def build(horizon: int = HORIZON, thresholds=THRESHOLDS, verbose: bool = True) -> dict:
    land = GB1Landscape()
    pool = start_pool(land)
    train, test = split_pool(pool)

    optima = {}
    visited = np.zeros(C.N_VARIANTS, dtype=bool)
    for tau in thresholds:
        viable = land.viable_nodes(tau)
        vals = np.array([best_reachable(land, int(s), tau, horizon, viable, visited)
                         for s in pool])
        optima[f"opt_{tau}"] = vals
        if verbose:
            f0 = land.fitness[pool]
            print(f"tau={tau:<5}  f* : mean {vals.mean():.3f}  median {np.median(vals):.3f} "
                  f" frac at global opt {np.mean(vals >= land.best_fitness - 1e-9):.3f} "
                  f" mean headroom {np.mean(vals - f0):.3f}")

    np.savez_compressed(
        TASKS_NPZ, pool=pool, train=train, test=test,
        horizon=np.array(horizon), thresholds=np.array(thresholds), **optima,
    )
    meta = {
        "n_pool": int(pool.size), "n_train": int(train.size), "n_test": int(test.size),
        "horizon": horizon, "thresholds": list(thresholds),
        "start_f_range": [START_F_LO, START_F_HI], "split_seed": SPLIT_SEED,
    }
    with open(C.RESULTS_DIR / "tasks_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    if verbose:
        print(meta)
        print(f"wrote {TASKS_NPZ}")
    return meta


class TaskSet:
    """Loaded start pool with O(1) lookup of the exact per-start optimum."""

    def __init__(self):
        if not TASKS_NPZ.exists():
            build(verbose=False)
        z = np.load(TASKS_NPZ)
        self.pool = z["pool"]
        self.train = z["train"]
        self.test = z["test"]
        self.horizon = int(z["horizon"])
        self.thresholds = tuple(float(t) for t in z["thresholds"])
        self._opt = {float(t): z[f"opt_{t}"] for t in self.thresholds}
        self._row = {int(s): i for i, s in enumerate(self.pool)}

    def optimum(self, start: int, threshold: float) -> float:
        return float(self._opt[float(threshold)][self._row[int(start)]])

    def normalised_score(self, start: int, threshold: float, f_start: float, f_best: float) -> float:
        opt = self.optimum(start, threshold)
        denom = opt - f_start
        if denom <= 1e-12:
            return 1.0
        return float(np.clip((f_best - f_start) / denom, 0.0, 1.0))


if __name__ == "__main__":
    build()
