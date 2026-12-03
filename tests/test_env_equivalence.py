"""Checks that the fast vectorised training environment agrees exactly with the
reference single-lineage environment, and that query accounting is honest.

Run:  python -m tests.test_env_equivalence
"""
from __future__ import annotations

import numpy as np

from src import config as C
from src.envs.landscape import GB1Landscape, decode, encode, neighbour_table
from src.envs.mutation_env import STOP_ACTION, MutationEnv, QueryCounter
from src.envs.tasks import TaskSet, best_reachable
from src.envs.vec_env import VecMutationEnv

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILURES.append(name)


def test_encoding():
    idx = np.random.default_rng(0).integers(0, C.N_VARIANTS, size=1000)
    check("encode(decode(i)) == i", np.array_equal(encode(decode(idx)), idx))


def test_neighbours(land):
    nt = neighbour_table()
    rng = np.random.default_rng(1)
    idx = rng.integers(0, C.N_VARIANTS, size=200)
    d0 = decode(idx)
    ok_ham = True
    ok_uniq = True
    for i, v in zip(idx, nt[idx]):
        d = decode(v)
        di = decode(np.array([i]))[0]
        if not np.all((d != di).sum(axis=1) == 1):
            ok_ham = False
        if len(set(v.tolist())) != C.N_SUBSTITUTIONS:
            ok_uniq = False
    check("every neighbour is Hamming distance 1", ok_ham)
    check("the 76 neighbours are distinct", ok_uniq)
    check("neighbour map is symmetric",
          all(i in set(nt[j].tolist()) for i in [int(idx[0])] for j in nt[int(idx[0])][:5]))


def test_vec_matches_single(land, tasks):
    """Drive both environments with identical action sequences."""
    rng = np.random.default_rng(7)
    tau, H = 0.1, tasks.horizon
    starts = rng.choice(tasks.train, size=40, replace=False)

    mismatches = 0
    for s in starts:
        acts = rng.integers(0, C.N_ACTIONS, size=H)

        counter = QueryCounter()
        single = MutationEnv(land, counter, threshold=tau, horizon=H, reward="dense")
        single.reset(int(s))
        s_rew, s_done = [], None
        for a in acts:
            _, r, term, trunc, _ = single.step(int(a))
            s_rew.append(r)
            if term or trunc:
                s_done = "term" if term else "trunc"
                break

        vec = VecMutationEnv(land, np.array([s]), 1, tau, H, "dense", seed=0)
        vec.cur[:] = s
        vec.t[:] = 0
        vec.cur_f[:] = land.f_safe(int(s))
        vec.start_f[:] = vec.cur_f
        vec.best_f[:] = vec.cur_f
        v_rew = []
        for a in acts:
            _, r, d, _ = vec.step(np.array([a]))
            v_rew.append(float(r[0]))
            if d[0]:
                break

        if len(s_rew) != len(v_rew) or not np.allclose(s_rew, v_rew, atol=1e-9):
            mismatches += 1
    check("vectorised env reproduces single env rewards and termination",
          mismatches == 0, f"{mismatches}/40 start states differed")


def test_viability_rules(land):
    """A commit below threshold must kill the lineage; unmeasured counts as death."""
    tau = 0.5
    counter = QueryCounter()
    env = MutationEnv(land, counter, threshold=tau, horizon=8)
    wt = land.wt_index
    env.reset(wt)
    nb = land.neighbours[wt]
    bad = int(np.argmin(np.where(np.isfinite(land.f_safe(nb)), land.f_safe(nb), np.inf)))
    _, r, term, _, info = env.step(bad)
    check("non-viable commit terminates the episode", term and env.record.failed)
    check("non-viable commit is penalised", r < 0)

    # The wild type happens to have all 76 neighbours measured, so pick a
    # viable start that actually has an unmeasured neighbour -- otherwise this
    # check silently never runs.
    viable = np.flatnonzero(land.viable_nodes(tau))
    has_gap = None
    for cand in viable:
        gaps = np.flatnonzero(~land.measured[land.neighbours[cand]])
        if gaps.size:
            has_gap = (int(cand), int(gaps[0]))
            break
    check("a viable variant with an unmeasured neighbour exists", has_gap is not None)
    if has_gap is not None:
        cand, action = has_gap
        counter2 = QueryCounter()
        env2 = MutationEnv(land, counter2, threshold=tau, horizon=8)
        env2.reset(cand)
        _, r2, term2, _, info2 = env2.step(action)
        check("unmeasured commit terminates as failure",
              term2 and env2.record.failed and info2["reason"] == "unmeasured",
              f"term={term2} failed={env2.record.failed} reason={info2.get('reason')}")
        check("unmeasured commit is penalised, not rewarded", r2 < 0, f"reward={r2}")


def test_query_accounting(land):
    """Probes and commits are both charged; repeats within a campaign are free."""
    counter = QueryCounter()
    env = MutationEnv(land, counter, threshold=0.1, horizon=8)
    env.reset(land.wt_index)
    q0 = counter.n_queries
    env.probe(np.arange(10))
    q1 = counter.n_queries
    env.probe(np.arange(10))  # identical probes: cached
    q2 = counter.n_queries
    check("probing 10 fresh neighbours costs 10 queries", q1 - q0 == 10, f"{q1 - q0}")
    check("re-probing the same neighbours is free", q2 == q1, f"{q2 - q1}")
    check("unique-variant count matches cache size", counter.n_unique == len(counter.cache))


def test_optimum_is_attainable(land, tasks):
    """The stored per-start optimum must be achievable by some viable path, and
    must never be beaten by any method (it is an upper bound)."""
    rng = np.random.default_rng(3)
    starts = rng.choice(tasks.test, size=15, replace=False)
    ok_upper = True
    ok_match = True
    for s in starts:
        for tau in tasks.thresholds:
            stored = tasks.optimum(int(s), tau)
            recomputed = best_reachable(land, int(s), tau, tasks.horizon)
            if abs(stored - recomputed) > 1e-9:
                ok_match = False
            if stored > land.best_fitness + 1e-9:
                ok_upper = False
    check("stored optimum matches a fresh BFS", ok_match)
    check("stored optimum never exceeds the global optimum", ok_upper)


def test_splits_disjoint(tasks):
    check("train and test start sets are disjoint",
          len(set(tasks.train.tolist()) & set(tasks.test.tolist())) == 0)
    check("train + test covers the pool",
          len(tasks.train) + len(tasks.test) == len(tasks.pool))


def main():
    land = GB1Landscape()
    tasks = TaskSet()
    print("encoding");               test_encoding()
    print("neighbour structure");    test_neighbours(land)
    print("env equivalence");        test_vec_matches_single(land, tasks)
    print("viability rules");        test_viability_rules(land)
    print("query accounting");       test_query_accounting(land)
    print("per-start optima");       test_optimum_is_attainable(land, tasks)
    print("task splits");            test_splits_disjoint(tasks)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
