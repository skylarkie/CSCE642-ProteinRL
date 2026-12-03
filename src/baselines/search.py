"""Non-RL search baselines under the probe/commit protocol.

Every baseline receives exactly the same environment, horizon, viability
threshold and per-episode query budget as the RL policies, and is charged for
every oracle call through the shared `QueryCounter`.

The methods differ only in how they spend their budget:

random            commit uniformly at random, never probe (cheapest, riskiest)
random_screen     probe k random neighbours, commit to the best viable one
greedy            probe *all* 76 neighbours, commit to the best strict
                  improvement, stop at a local optimum (classic hill climbing)
greedy_restart    random-restart stochastic hill climbing: probe k random
                  neighbours, step to a uniformly chosen improving one
anneal            simulated annealing: probe one random neighbour, accept by
                  the Metropolis rule, at most `horizon` accepted moves per
                  chain, restarting until the budget is spent
adalead           an adaptive-greedy evolutionary search in the style of
                  Sinai et al. (2020), adapted to single-substitution lineages
                  (see `_adalead_run` for exactly what was changed)

`greedy_restart`, `anneal` and `adalead` explore a candidate lineage with
probes only and commit the winning one at the end, through
`_run_with_restarts`; see that function for why no budget is reserved for the
commit phase.

`greedy` is the "all methods use the same viability rules" reference: it never
commits to a non-viable variant because it has paid to look at every
neighbour first.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src import config as C
from src.envs.mutation_env import STOP_ACTION, MutationEnv


@dataclass
class RunResult:
    start: int
    best_fitness: float
    final_fitness: float
    n_queries: int
    n_probe: int
    n_commit: int
    failed: bool
    n_steps: int
    had_decrease: bool
    had_reversion: bool
    best_variant_index: int


def _finish(env: MutationEnv, best_f: float, best_idx: int, counter_before: tuple) -> RunResult:
    rec = env.record
    n_probe = env.counter.n_probe_queries - counter_before[0]
    n_commit = env.counter.n_commit_queries - counter_before[1]
    return RunResult(
        start=env.start,
        best_fitness=float(best_f),
        final_fitness=float(rec.fitness[-1]),
        n_queries=n_probe + n_commit,
        n_probe=n_probe,
        n_commit=n_commit,
        failed=rec.failed,
        n_steps=rec.n_steps,
        had_decrease=rec.had_decrease,
        had_reversion=rec.had_reversion,
        best_variant_index=int(best_idx),
    )


def _budget_left(env: MutationEnv, before: tuple, budget: int) -> int:
    used = (env.counter.n_probe_queries - before[0]) + (env.counter.n_commit_queries - before[1])
    return budget - used


# ----------------------------------------------------------------- baselines
def random_walk(env: MutationEnv, start: int, budget: int, rng: np.random.Generator) -> RunResult:
    """Uniform random single substitutions, committed blind."""
    env.reset(start)
    before = (env.counter.n_probe_queries, env.counter.n_commit_queries)
    best_f, best_idx = env.cur_fitness, env.cur
    for _ in range(env.horizon):
        if _budget_left(env, before, budget) <= 0:
            break
        a = int(rng.integers(C.N_SUBSTITUTIONS))
        _, _, term, trunc, _ = env.step(a)
        if env.cur_fitness > best_f and not env.record.failed:
            best_f, best_idx = env.cur_fitness, env.cur
        if term or trunc:
            break
    return _finish(env, best_f, best_idx, before)


def random_screen(env: MutationEnv, start: int, budget: int, rng: np.random.Generator,
                  k: int | None = None) -> RunResult:
    """Probe k random neighbours per step, commit to the best viable one."""
    env.reset(start)
    before = (env.counter.n_probe_queries, env.counter.n_commit_queries)
    if k is None:
        k = max(1, budget // env.horizon)
    best_f, best_idx = env.cur_fitness, env.cur
    for _ in range(env.horizon):
        left = _budget_left(env, before, budget)
        if left <= 1:
            break
        kk = int(min(k, C.N_SUBSTITUTIONS, max(1, left - 1)))
        acts = rng.choice(C.N_SUBSTITUTIONS, size=kk, replace=False)
        vals = env.probe(acts)
        ok = vals >= env.threshold
        if not ok.any():
            break
        a = int(acts[np.argmax(np.where(ok, vals, -np.inf))])
        _, _, term, trunc, _ = env.step(a)
        if not env.record.failed and env.cur_fitness > best_f:
            best_f, best_idx = env.cur_fitness, env.cur
        if term or trunc:
            break
    return _finish(env, best_f, best_idx, before)


def greedy(env: MutationEnv, start: int, budget: int, rng: np.random.Generator,
           k: int | None = None) -> RunResult:
    """Best-improvement hill climbing.  With k=None it probes the full
    neighbourhood (76 queries per step, minus cache hits) and therefore never
    commits to a non-viable variant; it stops at a local optimum."""
    env.reset(start)
    before = (env.counter.n_probe_queries, env.counter.n_commit_queries)
    best_f, best_idx = env.cur_fitness, env.cur
    for _ in range(env.horizon):
        left = _budget_left(env, before, budget)
        if left <= 1:
            break
        if k is None:
            acts = np.arange(C.N_SUBSTITUTIONS)
        else:
            acts = rng.choice(C.N_SUBSTITUTIONS, size=int(min(k, C.N_SUBSTITUTIONS)), replace=False)
        acts = acts[: max(1, left - 1)]
        vals = env.probe(acts)
        ok = (vals >= env.threshold) & (vals > env.cur_fitness)
        if not ok.any():
            break  # local optimum (or nothing viable): stop rather than waste budget
        a = int(acts[np.argmax(np.where(ok, vals, -np.inf))])
        _, _, term, trunc, _ = env.step(a)
        if not env.record.failed and env.cur_fitness > best_f:
            best_f, best_idx = env.cur_fitness, env.cur
        if term or trunc:
            break
    return _finish(env, best_f, best_idx, before)


def _run_with_restarts(proposer, env: MutationEnv, start: int, budget: int,
                       rng: np.random.Generator, min_round_cost: int = 2,
                       max_rounds: int = 500, **kw) -> RunResult:
    """Driver for stochastic search methods.

    `proposer(env, start, budget_left, rng, **kw) -> (path, fitness)` explores a
    candidate lineage using **probes only**, charging the shared counter.  The
    driver restarts the proposer until the budget is spent, keeps the best
    lineage seen, and only then *commits* that lineage through `env.step`, so
    the reported trajectory obeys exactly the same rules as every other method.

    Without this, a method whose single run terminates early (annealing stops
    after `horizon` accepted moves; hill climbing stops at a local optimum)
    would silently leave most of its budget unspent and look artificially weak
    at large budgets.
    """
    env.reset(start)
    before = (env.counter.n_probe_queries, env.counter.n_commit_queries)
    f0 = env.cur_fitness
    best_path: list[int] = []
    best_f = f0

    for _ in range(max_rounds):
        # No budget is reserved for the commit phase: the winning lineage was
        # already probed, so replaying it hits the cache and costs nothing.
        # (Reserving `horizon` queries here would silently stop these methods
        # from acting at all at the smallest budgets.)
        left = _budget_left(env, before, budget)
        if left <= min_round_cost:
            break
        spent_before = _budget_left(env, before, budget)
        path, fval = proposer(env, start, left, rng, **kw)
        if fval > best_f:
            best_f, best_path = fval, list(path)
        if spent_before - _budget_left(env, before, budget) == 0:
            break  # the round bought no new information

    for a in best_path[: env.horizon]:
        _, _, term, trunc, _ = env.step(int(a))
        if term or trunc or env.record.failed:
            break
    # Credit the best variant actually reached by a viable commit, exactly as
    # the other methods and the RL policies do.  `env.best_fitness` only ever
    # advances on a successful commit, so a lineage that dies still keeps
    # credit for what it had already built -- it does not fall back to `f0`.
    # (These methods probe before committing and never failed in any of our
    # 162,000 episodes, so this branch is unexercised; it is written this way
    # so the accounting is uniform rather than accidentally correct.)
    return _finish(env, env.best_fitness, env.cur, before)


def _anneal_chain(env: MutationEnv, start: int, budget_left: int,
                  rng: np.random.Generator, t_start: float = 0.3,
                  t_end: float = 0.01) -> tuple[list[int], float]:
    """One simulated-annealing chain, explored by probing only.

    A proposal is rejected outright if non-viable -- probing lets the method
    look before it leaps -- and otherwise accepted by the Metropolis rule on
    log-fitness.  At most `horizon` moves are accepted, since a chain is a
    candidate lineage.
    """
    cur_idx, cur_f = start, float(env.land.f_safe(start))
    path: list[int] = []
    best_path, best_f = [], cur_f
    max_props = max(1, budget_left)
    for n_prop in range(max_props):
        if len(path) >= env.horizon:
            break
        temp = t_start * (t_end / t_start) ** (n_prop / max_props)
        a = int(rng.integers(C.N_SUBSTITUTIONS))
        val = float(env.probe_from(cur_idx, [a])[0])
        if val < env.threshold:
            continue
        delta = np.log10(max(val, 1e-4)) - np.log10(max(cur_f, 1e-4))
        if delta >= 0 or rng.random() < np.exp(delta / max(temp, 1e-6)):
            cur_idx = int(env.land.neighbours[cur_idx][a])
            cur_f = val
            path = path + [a]
            if cur_f > best_f:
                best_f, best_path = cur_f, list(path)
    return best_path, best_f


def anneal(env: MutationEnv, start: int, budget: int, rng: np.random.Generator,
           t_start: float = 0.3, t_end: float = 0.01) -> RunResult:
    """Simulated annealing with restarts."""
    return _run_with_restarts(_anneal_chain, env, start, budget, rng,
                              t_start=t_start, t_end=t_end)


def _stochastic_climb(env: MutationEnv, start: int, budget_left: int,
                      rng: np.random.Generator, k: int = 8) -> tuple[list[int], float]:
    """One stochastic hill-climbing run: probe k random neighbours and move to
    a *uniformly chosen improving* one (not the best), so that restarts explore
    genuinely different paths."""
    cur_idx, cur_f = start, float(env.land.f_safe(start))
    path: list[int] = []
    spent = 0
    k = max(1, min(k, budget_left))
    while len(path) < env.horizon and spent + k <= budget_left:
        acts = rng.choice(C.N_SUBSTITUTIONS, size=min(k, C.N_SUBSTITUTIONS), replace=False)
        vals = env.probe_from(cur_idx, acts)
        spent += len(acts)
        ok = (vals >= env.threshold) & (vals > cur_f)
        if not ok.any():
            break
        j = int(rng.choice(np.flatnonzero(ok)))
        cur_idx = int(env.land.neighbours[cur_idx][acts[j]])
        cur_f = float(vals[j])
        path.append(int(acts[j]))
    return path, cur_f


def greedy_restart(env: MutationEnv, start: int, budget: int, rng: np.random.Generator,
                   k: int = 8) -> RunResult:
    """Random-restart stochastic hill climbing."""
    return _run_with_restarts(_stochastic_climb, env, start, budget, rng, k=k)


def _adalead_run(env: MutationEnv, start: int, budget_left: int, rng: np.random.Generator,
                 kappa: float = 0.05, mu: float = 1.0,
                 n_parents: int = 4) -> tuple[list[int], float]:
    """One AdaLead population search, explored by probing only.

    Faithful to AdaLead's core idea (Sinai et al., 2020): keep only the
    sequences whose fitness is within a relative threshold `kappa` of the best
    seen, then *roll out* each of them by repeated random mutation, extending a
    rollout only while it keeps improving on its own previous fitness.

    Adapted in three ways, all forced by our setting and applied to every
    method equally:
      1. mutations are restricted to the four mutable sites (our action set);
      2. recombination is dropped, because a lineage is a single sequence
         rather than a population of crossover parents;
      3. a rollout may not exceed the horizon in substitutions from the start,
         and the winning lineage is replayed through the environment, so the
         reported trajectory obeys the same commit rules as every other method.

    We did not use the FLEXS implementation: its interface proposes batches
    against a landscape model and has no notion of a viability-constrained
    lineage. The algorithm above is reimplemented from the paper's description.
    """
    land = env.land
    f0 = float(land.f_safe(start))
    best_path: list[int] = []
    best_f = f0
    population = [(int(start), [], f0)]
    n_branch = max(1, int(round(mu)) * 4)
    spent = 0

    for _ in range(200):
        if spent + n_branch > budget_left or not population:
            break
        f_max = max(max(p[2] for p in population), best_f)
        parents = [p for p in population if p[2] >= f_max * (1.0 - kappa)] or list(population)
        rng.shuffle(parents)

        children: list[tuple] = []
        for (idx, path, fval) in parents:
            cur_idx, cur_path, cur_f = idx, list(path), fval
            while len(cur_path) < env.horizon and spent + n_branch <= budget_left:
                acts = rng.choice(C.N_SUBSTITUTIONS, size=min(n_branch, C.N_SUBSTITUTIONS),
                                  replace=False)
                vals = env.probe_from(cur_idx, acts)
                spent += len(acts)
                ok = vals >= env.threshold
                if not ok.any():
                    break
                j = int(np.argmax(np.where(ok, vals, -np.inf)))
                if vals[j] <= cur_f:
                    break  # this rollout has stopped improving
                cur_idx = int(land.neighbours[cur_idx][acts[j]])
                cur_path = cur_path + [int(acts[j])]
                cur_f = float(vals[j])
                if cur_f > best_f:
                    best_f, best_path = cur_f, list(cur_path)
            children.append((cur_idx, cur_path, cur_f))

        if not children:
            break
        children.sort(key=lambda p: -p[2])
        population = children[:n_parents]

    return best_path, best_f


def adalead(env: MutationEnv, start: int, budget: int, rng: np.random.Generator,
            kappa: float = 0.05, mu: float = 1.0) -> RunResult:
    """AdaLead-style adaptive greedy search, with restarts."""
    return _run_with_restarts(_adalead_run, env, start, budget, rng,
                              kappa=kappa, mu=mu)


BASELINES = {
    "random": random_walk,
    "random_screen": random_screen,
    "greedy": greedy,
    "greedy_restart": greedy_restart,
    "anneal": anneal,
    "adalead": adalead,
}
