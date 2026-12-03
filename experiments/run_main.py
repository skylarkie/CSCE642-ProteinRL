"""Main experiment: RL vs. non-RL search under a viability constraint.

For each viability threshold and each seed we

  1. train PPO on the TRAIN split of start states with the frozen
     hyper-parameters selected in `experiments/tune_ppo.py`;
  2. evaluate, on the same held-out TEST starts and under the same horizon and
     query accounting,
       * the pure policy (commits directly; <= horizon queries per episode),
       * the policy-guided screening hybrid for several probe widths k,
       * every search baseline across a grid of per-episode query budgets.

Everything is written out at the level of individual episodes, so every table
and figure in the report is recomputable from `results/main_episodes.csv.gz`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.agents.ppo import PPOConfig, PPOPolicy, save, train_ppo
from src.baselines.search import BASELINES
from src.envs.landscape import GB1Landscape
from src.envs.tasks import TaskSet
from src.evaluate import evaluate_method

# Frozen by the two-stage search in experiments/tune_ppo.py (60 trials).
# Tie between entropy_coef 0.03 and 0.06 at 2M steps was broken towards 0.06,
# which was clearly more stable at the shorter 1M budget.
BEST_PPO = dict(total_steps=2_000_000, entropy_coef=0.06, lr=3e-4, fail_penalty=1.0)

BUDGETS = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
PROBE_K = (0, 1, 2, 4, 8, 16, 32, 76)
N_EVAL_STARTS = 300
EVAL_SUBSET_SEED = 4242


def eval_starts(tasks: TaskSet) -> np.ndarray:
    rng = np.random.default_rng(EVAL_SUBSET_SEED)
    n = min(N_EVAL_STARTS, tasks.test.size)
    return np.sort(rng.choice(tasks.test, size=n, replace=False))


def run_cell(job):
    """One (threshold, seed) cell: train once, then evaluate everything."""
    import torch
    torch.set_num_threads(1)
    threshold, seed, model_dir = job

    land = GB1Landscape()
    tasks = TaskSet()
    starts = eval_starts(tasks)

    cfg = PPOConfig(threshold=threshold, horizon=tasks.horizon, seed=seed, **BEST_PPO)
    net, stats = train_ppo(cfg, land, tasks.train, verbose=False)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    save(net, stats, Path(model_dir) / f"ppo_tau{threshold}_seed{seed}.pt")

    frames = []

    # The pure policy and the policy-guided screening hybrid.  A huge nominal
    # budget is passed because what we report is the number of queries the
    # method actually *used*, not the cap.
    for k in PROBE_K:
        pol = PPOPolicy(net, probe_k=k)
        name = "ppo" if k == 0 else f"ppo_probe{k}"
        frames.append(evaluate_method(pol, land, tasks, starts, threshold, 100_000,
                                      seed=seed, method_name=name))

    for bname, fn in BASELINES.items():
        for B in BUDGETS:
            frames.append(evaluate_method(fn, land, tasks, starts, threshold, B,
                                          seed=seed, method_name=bname))

    df = pd.concat(frames, ignore_index=True)
    df["train_unique_queries"] = stats["train_unique_queries"]
    df["train_env_steps"] = stats["train_env_steps"]
    return df, {"threshold": threshold, "seed": seed,
                "train_unique_queries": stats["train_unique_queries"],
                "train_env_steps": stats["train_env_steps"],
                "wall_seconds": stats["wall_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.01, 0.1, 0.25, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=C.cpu_budget())
    ap.add_argument("--model-dir", default=str(C.MODEL_DIR / "main"))
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "main_episodes.csv.gz"))
    args = ap.parse_args()

    jobs = [(t, s, args.model_dir) for t in args.thresholds for s in args.seeds]
    print(f"{len(jobs)} cells (threshold x seed) on {args.workers} workers", flush=True)

    from multiprocessing import Pool
    frames, meta = [], []
    with Pool(args.workers) as pool:
        for i, (df, m) in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            frames.append(df)
            meta.append(m)
            print(f"  [{i}/{len(jobs)}] tau={m['threshold']} seed={m['seed']} "
                  f"train_q={m['train_unique_queries']:,} ({m['wall_seconds']:.0f}s)", flush=True)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False, compression="gzip")
    with open(C.RESULTS_DIR / "main_meta.json", "w") as fh:
        json.dump({"ppo_config": BEST_PPO, "budgets": list(BUDGETS),
                   "probe_k": list(PROBE_K), "n_eval_starts": int(N_EVAL_STARTS),
                   "eval_subset_seed": EVAL_SUBSET_SEED, "cells": meta}, fh, indent=2)
    print(f"\n{len(df):,} episodes -> {args.out}")


if __name__ == "__main__":
    main()
