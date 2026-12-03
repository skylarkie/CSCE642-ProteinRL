"""How much landscape must the policy measure before it is worth training?

Two questions the main experiment cannot answer on its own:

1. **Training-budget sweep.**  Train PPO for a range of environment-step
   budgets and record both the held-out test score and the number of *unique
   variants* the agent had measured.  This gives the amortisation curve: the
   up-front oracle cost of a policy, against what that policy then buys at
   deployment.

2. **Threshold transfer.**  Train at one viability threshold and evaluate at
   another.  If a policy trained at tau = 0.01 still performs at tau = 0.5, it
   has learned the shape of the landscape rather than the particular
   constraint; if it collapses, the constraint is part of what it learned.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from src import config as C
from src.agents.ppo import PPOConfig, PPOPolicy, train_ppo
from src.envs.landscape import GB1Landscape
from src.envs.tasks import TaskSet
from src.evaluate import evaluate_method
from experiments.run_main import BEST_PPO, eval_starts

STEP_BUDGETS = (25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000)
TRANSFER_THRESHOLDS = (0.01, 0.1, 0.25, 0.5)


def scaling_cell(job):
    import torch
    torch.set_num_threads(1)
    steps, seed, threshold = job
    land, tasks = GB1Landscape(), TaskSet()
    cfg = PPOConfig(threshold=threshold, horizon=tasks.horizon, seed=seed,
                    **{**BEST_PPO, "total_steps": steps})
    net, stats = train_ppo(cfg, land, tasks.train, verbose=False)
    df = evaluate_method(PPOPolicy(net, probe_k=0), land, tasks, eval_starts(tasks),
                         threshold, 100_000, seed=seed, method_name="ppo")
    return {
        "total_steps": steps, "seed": seed, "threshold": threshold,
        "train_unique_queries": stats["train_unique_queries"],
        "train_env_steps": stats["train_env_steps"],
        "test_score": float(df["score"].mean()),
        "test_f_best": float(df["f_best"].mean()),
        "test_fail": float(df["failed"].mean()),
        "test_queries": float(df["n_queries"].mean()),
        "test_global": float(df["reached_global"].mean()),
    }


def transfer_cell(job):
    import torch
    torch.set_num_threads(1)
    train_tau, seed = job
    land, tasks = GB1Landscape(), TaskSet()
    cfg = PPOConfig(threshold=train_tau, horizon=tasks.horizon, seed=seed, **BEST_PPO)
    net, stats = train_ppo(cfg, land, tasks.train, verbose=False)
    rows = []
    for test_tau in TRANSFER_THRESHOLDS:
        df = evaluate_method(PPOPolicy(net, probe_k=0), land, tasks, eval_starts(tasks),
                             test_tau, 100_000, seed=seed, method_name="ppo")
        rows.append({"train_tau": train_tau, "test_tau": test_tau, "seed": seed,
                     "test_score": float(df["score"].mean()),
                     "test_fail": float(df["failed"].mean()),
                     "test_global": float(df["reached_global"].mean()),
                     "test_queries": float(df["n_queries"].mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=C.cpu_budget())
    ap.add_argument("--skip-transfer", action="store_true")
    ap.add_argument("--skip-scaling", action="store_true",
                    help="reuse an existing results/scaling.csv")
    args = ap.parse_args()
    from multiprocessing import Pool

    if not args.skip_scaling:
        jobs = [(s, sd, args.threshold) for s in STEP_BUDGETS for sd in args.seeds]
        print(f"scaling: {len(jobs)} cells", flush=True)
        with Pool(args.workers) as pool:
            rows = []
            for i, r in enumerate(pool.imap_unordered(scaling_cell, jobs), 1):
                rows.append(r)
                print(f"  [{i}/{len(jobs)}] steps={r['total_steps']:>9,} seed={r['seed']} "
                      f"q={r['train_unique_queries']:>6,} score={r['test_score']:.3f}",
                      flush=True)
        sc = pd.DataFrame(rows)
        sc.to_csv(C.RESULTS_DIR / "scaling.csv", index=False)
        print("\n" + sc.groupby("total_steps").agg(
            train_q=("train_unique_queries", "mean"),
            score=("test_score", "mean"),
            score_se=("test_score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
            queries=("test_queries", "mean"),
            glob=("test_global", "mean")).to_string())

    if not args.skip_transfer:
        jobs = [(t, sd) for t in TRANSFER_THRESHOLDS for sd in args.seeds]
        print(f"\ntransfer: {len(jobs)} cells", flush=True)
        with Pool(args.workers) as pool:
            rows = []
            for i, rr in enumerate(pool.imap_unordered(transfer_cell, jobs), 1):
                rows.extend(rr)
                print(f"  [{i}/{len(jobs)}] done", flush=True)
        tr = pd.DataFrame(rows)
        tr.to_csv(C.RESULTS_DIR / "threshold_transfer.csv", index=False)
        piv = tr.pivot_table(index="train_tau", columns="test_tau", values="test_score")
        print("\ntest score, rows = training tau, cols = evaluation tau")
        print(piv.round(3).to_string())
    print("\nwrote results/scaling.csv and results/threshold_transfer.csv")


if __name__ == "__main__":
    main()
