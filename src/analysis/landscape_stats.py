"""Exact structural analysis of the viability-constrained GB1 landscape.

Because the four-site landscape is fully enumerable we can compute, for every
viability threshold tau and horizon H, quantities that are normally
unavailable in protein design:

  * the viable subgraph (measured variants with fitness >= tau),
  * the set of variants reachable from the wild type by viable single
    substitution paths of length <= H  (breadth-first search),
  * f*_reach(tau, H) = the best fitness that any method *could* attain,
  * where strict greedy hill climbing from the wild type gets stuck,
  * whether f*_reach is attainable by a monotonically improving path, i.e.
    whether an indirect (temporarily deleterious) path is *required*.

These give a regret denominator that separates search failure from genuine
inaccessibility, and they tell us a priori in which regimes planning can
possibly pay off.
"""
from __future__ import annotations

import argparse
import json
from collections import deque

import numpy as np

from src import config as C
from src.envs.landscape import GB1Landscape


def bfs_depths(land: GB1Landscape, threshold: float, start: int, max_depth: int) -> np.ndarray:
    """Depth of every variant in the viable subgraph, -1 if unreachable."""
    viable = land.viable_nodes(threshold)
    depth = np.full(C.N_VARIANTS, -1, dtype=np.int16)
    if not viable[start]:
        return depth
    depth[start] = 0
    frontier = np.array([start], dtype=np.int64)
    for d in range(1, max_depth + 1):
        nxt = land.neighbours[frontier].ravel().astype(np.int64)
        nxt = nxt[viable[nxt] & (depth[nxt] < 0)]
        if nxt.size == 0:
            break
        nxt = np.unique(nxt)
        depth[nxt] = d
        frontier = nxt
    return depth


def monotone_reachable(land: GB1Landscape, threshold: float, start: int, max_depth: int) -> np.ndarray:
    """Variants reachable by a path that never decreases fitness (and stays
    viable), within `max_depth` substitutions.  This is the set a perfectly
    lucky *non-decreasing* searcher could attain; anything outside it needs an
    indirect path."""
    viable = land.viable_nodes(threshold)
    f = land.f_safe(np.arange(C.N_VARIANTS))
    best_depth = np.full(C.N_VARIANTS, np.iinfo(np.int32).max, dtype=np.int32)
    if not viable[start]:
        return np.zeros(C.N_VARIANTS, dtype=bool)
    best_depth[start] = 0
    frontier = deque([start])
    while frontier:
        u = frontier.popleft()
        du = best_depth[u]
        if du >= max_depth:
            continue
        nb = land.neighbours[u].astype(np.int64)
        ok = viable[nb] & (f[nb] >= f[u]) & (best_depth[nb] > du + 1)
        for v in nb[ok]:
            best_depth[v] = du + 1
            frontier.append(int(v))
    return best_depth < np.iinfo(np.int32).max


def greedy_ascent(land: GB1Landscape, threshold: float, start: int, max_steps: int = 64):
    """Strict best-improvement hill climbing in the viable subgraph."""
    cur = start
    path = [cur]
    for _ in range(max_steps):
        nb = land.neighbours[cur].astype(np.int64)
        fn = land.f_safe(nb).copy()
        fn[fn < threshold] = -np.inf
        j = int(np.argmax(fn))
        if not np.isfinite(fn[j]) or fn[j] <= land.f_safe(cur):
            break
        cur = int(nb[j])
        path.append(cur)
    return path


def count_local_optima(land: GB1Landscape, threshold: float, subset: np.ndarray) -> int:
    """Viable variants in `subset` with no strictly better viable neighbour."""
    idx = np.flatnonzero(subset)
    if idx.size == 0:
        return 0
    f = land.f_safe(np.arange(C.N_VARIANTS))
    out = 0
    for chunk in np.array_split(idx, max(1, idx.size // 20000)):
        nb = land.neighbours[chunk].astype(np.int64)
        fn = np.where(land.viable_nodes(threshold)[nb], f[nb], -np.inf)
        out += int((fn.max(axis=1) <= f[chunk]).sum())
    return out


def analyse(thresholds, horizons, max_depth=20):
    land = GB1Landscape()
    rows = []
    for tau in thresholds:
        viable = land.viable_nodes(tau)
        depth = bfs_depths(land, tau, land.wt_index, max_depth)
        reach_any = depth >= 0
        mono = monotone_reachable(land, tau, land.wt_index, max_depth)
        gpath = greedy_ascent(land, tau, land.wt_index)
        row = {
            "tau": float(tau),
            "tau_over_wt": float(tau / land.wt_fitness),
            "n_viable": int(viable.sum()),
            "frac_viable_of_measured": float(viable.sum() / land.measured.sum()),
            "n_reachable": int(reach_any.sum()),
            "n_local_optima_reachable": count_local_optima(land, tau, reach_any),
            "greedy_endpoint": land.variant(gpath[-1]),
            "greedy_fitness": float(land.f(gpath[-1])),
            "greedy_steps": len(gpath) - 1,
            "f_best_reachable_unbounded": float(np.nanmax(land.f_safe(np.flatnonzero(reach_any)))),
            "f_best_monotone_unbounded": float(np.nanmax(land.f_safe(np.flatnonzero(mono)))),
        }
        for H in horizons:
            sel = reach_any & (depth <= H)
            row[f"n_reachable_H{H}"] = int(sel.sum())
            row[f"f_best_reachable_H{H}"] = float(np.nanmax(land.f_safe(np.flatnonzero(sel))))
            selm = monotone_reachable(land, tau, land.wt_index, H)
            row[f"f_best_monotone_H{H}"] = float(np.nanmax(land.f_safe(np.flatnonzero(selm))))
        rows.append(row)
    return land, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "landscape_stats.json"))
    args = ap.parse_args()

    land, rows = analyse(args.thresholds, args.horizons)
    meta = {
        "wild_type": C.WILD_TYPE,
        "wt_fitness": land.wt_fitness,
        "global_best_variant": land.variant(land.best_index),
        "global_best_fitness": land.best_fitness,
        "n_measured": int(land.measured.sum()),
        "rows": rows,
    }
    with open(args.out, "w") as fh:
        json.dump(meta, fh, indent=2)

    hdr = ("tau", "viable", "reach", "optima", "greedy", "f_greedy",
           "f_reach_inf", "f_mono_inf", "f_reach_H8", "f_mono_H8")
    print(f"{hdr[0]:>6} {hdr[1]:>8} {hdr[2]:>8} {hdr[3]:>7} {hdr[4]:>7} "
          f"{hdr[5]:>9} {hdr[6]:>12} {hdr[7]:>11} {hdr[8]:>11} {hdr[9]:>10}")
    for r in rows:
        print(f"{r['tau']:>6.2f} {r['n_viable']:>8d} {r['n_reachable']:>8d} "
              f"{r['n_local_optima_reachable']:>7d} {r['greedy_endpoint']:>7} "
              f"{r['greedy_fitness']:>9.3f} {r['f_best_reachable_unbounded']:>12.3f} "
              f"{r['f_best_monotone_unbounded']:>11.3f} "
              f"{r['f_best_reachable_H8']:>11.3f} {r['f_best_monotone_H8']:>10.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
