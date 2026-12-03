"""Shared evaluation harness.

Every method -- baseline or learned policy -- is scored by the same function,
on the same held-out start states, under the same horizon, threshold and
per-episode query budget.

Each evaluation episode gets a **fresh cache**: it is an independent design
campaign, so a variant measured in one campaign is not free in the next.  This
makes "queries per episode" directly comparable across methods.  (Training
queries are accounted separately, at the run level; see `src/agents/ppo.py`.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.envs.landscape import GB1Landscape
from src.envs.mutation_env import MutationEnv, QueryCounter
from src.envs.tasks import TaskSet


def evaluate_method(
    method,
    land: GB1Landscape,
    tasks: TaskSet,
    starts,
    threshold: float,
    budget: int,
    seed: int,
    horizon: int | None = None,
    method_name: str = "method",
    env_kwargs: dict | None = None,
    **method_kwargs,
) -> pd.DataFrame:
    """Run `method(env, start, budget, rng, **kwargs) -> RunResult` on each start."""
    horizon = horizon or tasks.horizon
    rng = np.random.default_rng(seed)
    rows = []
    for start in starts:
        counter = QueryCounter(budget=np.inf)  # fresh cache per campaign
        env = MutationEnv(land, counter, threshold=threshold, horizon=horizon, rng=rng,
                          **(env_kwargs or {}))
        res = method(env, int(start), int(budget), rng, **method_kwargs)
        f_start = float(land.fitness[int(start)])
        opt = tasks.optimum(int(start), threshold)
        rows.append({
            "method": method_name,
            "threshold": threshold,
            "budget": budget,
            "seed": seed,
            "start": int(start),
            "f_start": f_start,
            "f_opt": opt,
            "f_best": res.best_fitness,
            "f_final": res.final_fitness,
            "score": tasks.normalised_score(int(start), threshold, f_start, res.best_fitness),
            "regret": max(0.0, opt - res.best_fitness),
            "n_queries": res.n_queries,
            "n_probe": res.n_probe,
            "n_commit": res.n_commit,
            "failed": bool(res.failed),
            "n_steps": res.n_steps,
            "had_decrease": bool(res.had_decrease),
            "had_reversion": bool(res.had_reversion),
            "reached_global": bool(res.best_fitness >= land.best_fitness - 1e-9),
            "top_decile": bool(res.best_fitness >= 0.9 * opt),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, by=("method", "threshold", "budget")) -> pd.DataFrame:
    """Per-seed means, then mean +/- standard error across seeds.

    Seeds are the unit of replication: within a seed the episodes share a
    policy and a random stream, so averaging episodes first and taking the
    spread across seeds is the honest error bar.
    """
    by = list(by)
    per_seed = df.groupby(by + ["seed"], as_index=False).agg(
        score=("score", "mean"),
        f_best=("f_best", "mean"),
        regret=("regret", "mean"),
        n_queries=("n_queries", "mean"),
        fail_rate=("failed", "mean"),
        reached_global=("reached_global", "mean"),
        top_decile=("top_decile", "mean"),
        had_decrease=("had_decrease", "mean"),
        had_reversion=("had_reversion", "mean"),
    )
    agg = per_seed.groupby(by, as_index=False).agg(
        n_seeds=("seed", "nunique"),
        score_mean=("score", "mean"), score_se=("score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        f_best_mean=("f_best", "mean"), f_best_se=("f_best", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        regret_mean=("regret", "mean"), regret_se=("regret", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        queries_mean=("n_queries", "mean"),
        fail_mean=("fail_rate", "mean"), fail_se=("fail_rate", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        global_mean=("reached_global", "mean"),
        global_se=("reached_global", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        decile_mean=("top_decile", "mean"),
        decile_se=("top_decile", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        decrease_mean=("had_decrease", "mean"),
        reversion_mean=("had_reversion", "mean"),
    )
    return agg
