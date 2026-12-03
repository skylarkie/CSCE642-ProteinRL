"""Hyper-parameter search for PPO, on a validation split carved out of TRAIN.

Methodology (fixed before any numbers were looked at):
  * tuning happens at a single predefined threshold, tau = 0.1;
  * the selection metric is the normalised score of the pure policy
    (probe_k = 0) on 200 *validation* starts held out of the training split;
  * the test split is never touched here;
  * the winning configuration is then frozen and reused unchanged for every
    threshold, every seed and every ablation in the main experiments.

Every trial is written to results/hyperparameter_search.json, so the report can
state exactly which values were tried and how many trials were run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import asdict

import numpy as np
import pandas as pd

from src import config as C
from src.agents.ppo import PPOConfig, PPOPolicy, train_ppo
from src.envs.landscape import GB1Landscape
from src.envs.tasks import TaskSet
from src.evaluate import evaluate_method

TUNE_THRESHOLD = 0.1
N_VAL = 200
VAL_SEED = 991


def split_train_val(tasks: TaskSet):
    rng = np.random.default_rng(VAL_SEED)
    perm = rng.permutation(tasks.train.size)
    val = tasks.train[perm[:N_VAL]]
    sub_train = tasks.train[perm[N_VAL:]]
    return sub_train, val


def run_trial(args):
    import torch
    torch.set_num_threads(1)
    overrides, seed = args
    land = GB1Landscape()
    tasks = TaskSet()
    sub_train, val = split_train_val(tasks)
    cfg = PPOConfig(threshold=TUNE_THRESHOLD, seed=seed, **overrides)
    net, stats = train_ppo(cfg, land, sub_train, verbose=False)
    pol = PPOPolicy(net, probe_k=0)
    df = evaluate_method(pol, land, tasks, val, TUNE_THRESHOLD, 10_000,
                         seed=seed, method_name="ppo")
    return {
        **overrides,
        "seed": seed,
        "val_score": float(df["score"].mean()),
        "val_f_best": float(df["f_best"].mean()),
        "val_fail_rate": float(df["failed"].mean()),
        "val_queries": float(df["n_queries"].mean()),
        "train_unique_queries": int(stats["train_unique_queries"]),
        "wall_seconds": float(stats["wall_seconds"]),
    }


# Stage 1: a coarse grid over the four parameters we had no prior for.
GRID = {
    "total_steps": [300_000, 1_000_000],
    "entropy_coef": [0.003, 0.01, 0.03],
    "lr": [1e-4, 3e-4],
    "fail_penalty": [1.0, 3.0],
}

# Stage 2: refine around the stage-1 winner (1M steps, entropy 0.03, lr 3e-4,
# penalty 1.0), which sat on the edge of the grid in both steps and entropy.
GRID_STAGE2 = {
    "total_steps": [1_000_000, 2_000_000],
    "entropy_coef": [0.03, 0.06],
    "lr": [3e-4],
    "fail_penalty": [1.0],
}

GRIDS = {"1": GRID, "2": GRID_STAGE2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--workers", type=int, default=C.cpu_budget())
    ap.add_argument("--stage", choices=["1", "2"], default="1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    grid = GRIDS[args.stage]
    if args.out is None:
        suffix = "" if args.stage == "1" else f"_stage{args.stage}"
        args.out = str(C.RESULTS_DIR / f"hyperparameter_search{suffix}.json")

    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*(grid[k] for k in keys))]
    jobs = [(c, s) for c in combos for s in args.seeds]
    print(f"{len(combos)} configurations x {len(args.seeds)} seeds = {len(jobs)} trials")

    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_trial, jobs), 1):
            results.append(r)
            print(f"  [{i}/{len(jobs)}] score={r['val_score']:.3f} "
                  f"steps={r['total_steps']} ent={r['entropy_coef']} lr={r['lr']} "
                  f"pen={r['fail_penalty']} seed={r['seed']}", flush=True)

    df = pd.DataFrame(results)
    agg = (df.groupby(keys, as_index=False)
             .agg(val_score=("val_score", "mean"),
                  val_score_sd=("val_score", "std"),
                  val_fail=("val_fail_rate", "mean"),
                  train_q=("train_unique_queries", "mean"),
                  secs=("wall_seconds", "mean"))
             .sort_values("val_score", ascending=False))
    print("\n" + agg.to_string(index=False))

    best = agg.iloc[0]
    best_cfg = {k: (int(best[k]) if k == "total_steps" else float(best[k])) for k in keys}
    payload = {
        "protocol": {
            "tuning_threshold": TUNE_THRESHOLD,
            "n_validation_starts": N_VAL,
            "validation_drawn_from": "train split only",
            "selection_metric": "mean normalised score of the pure policy (probe_k=0)",
            "n_configurations": len(combos),
            "n_seeds_per_configuration": len(args.seeds),
            "n_trials_total": len(jobs),
            "stage": args.stage,
            "grid": {k: list(map(float, v)) for k, v in grid.items()},
        },
        "best_config": best_cfg,
        "all_trials": results,
        "aggregated": agg.to_dict(orient="records"),
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nbest: {best_cfg}\nwrote {args.out}")


if __name__ == "__main__":
    main()
