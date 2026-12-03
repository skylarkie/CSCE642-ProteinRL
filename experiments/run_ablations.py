"""Ablations, all at the tuning threshold tau = 0.1 with the frozen PPO config.

  onehot_dense   the main configuration (reference row)
  terminal       terminal-fitness reward instead of dense shaping
  no_penalty     fail_penalty = 0: nothing discourages killing the lineage
  masked         ground-truth viability mask supplied to the policy.  This is
                 an *upper bound*, not a competitor: computing the mask would
                 cost 76 oracle queries per state, which is exactly the cost
                 the pure policy avoids.
  esm2           frozen ESM-2 site embeddings (PCA to 128) instead of one-hot
  small_train    1/5 of the training starts, to separate "learned the
                 landscape" from "learned this particular start distribution"

Each row also reports the policy's score on TRAIN starts alongside TEST
starts, so the generalisation gap is visible.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from src import config as C
from src.agents.ppo import PPOConfig, PPOPolicy, train_ppo
from src.envs.landscape import GB1Landscape
from src.envs.tasks import TaskSet
from src.evaluate import evaluate_method
from experiments.run_main import BEST_PPO, eval_starts

ABL_THRESHOLD = 0.1

VARIANTS = {
    "onehot_dense": {},
    "terminal":     {"reward": "terminal"},
    "no_penalty":   {"fail_penalty": 0.0},
    "masked":       {"mask_actions": True},
    "esm2":         {"_repr": "esm2"},
    "small_train":  {"_train_frac": 0.2},
}


def run_cell(job):
    import torch
    torch.set_num_threads(1)
    name, seed = job
    spec = dict(VARIANTS[name])
    repr_kind = spec.pop("_repr", "onehot")
    train_frac = spec.pop("_train_frac", 1.0)

    land = GB1Landscape()
    tasks = TaskSet()

    embeddings = None
    if repr_kind == "esm2":
        from src.data.esm_embeddings import load_pca_embeddings
        embeddings = load_pca_embeddings()

    train = tasks.train
    if train_frac < 1.0:
        rng = np.random.default_rng(1234)
        train = np.sort(rng.choice(train, size=int(train_frac * train.size), replace=False))

    overrides = {**BEST_PPO, **spec}
    cfg = PPOConfig(threshold=ABL_THRESHOLD, horizon=tasks.horizon, seed=seed, **overrides)
    net, stats = train_ppo(cfg, land, train, verbose=False, embeddings=embeddings)

    env_kwargs = {"embeddings": embeddings} if embeddings is not None else {}
    # The masked agent must deploy under the same information it trained with.
    pol = PPOPolicy(net, probe_k=0, use_oracle_mask=bool(spec.get("mask_actions", False)))

    test_starts = eval_starts(tasks)
    rng = np.random.default_rng(seed)
    train_starts = np.sort(rng.choice(train, size=min(300, train.size), replace=False))

    out = {"ablation": name, "seed": seed,
           "train_unique_queries": stats["train_unique_queries"],
           "n_train_starts": int(train.size)}
    for split, starts in (("test", test_starts), ("train", train_starts)):
        df = evaluate_method(pol, land, tasks, starts, ABL_THRESHOLD, 100_000,
                             seed=seed, method_name=name, env_kwargs=env_kwargs)
        out[f"{split}_score"] = float(df["score"].mean())
        out[f"{split}_f_best"] = float(df["f_best"].mean())
        out[f"{split}_fail"] = float(df["failed"].mean())
        out[f"{split}_queries"] = float(df["n_queries"].mean())
        out[f"{split}_global"] = float(df["reached_global"].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--workers", type=int, default=C.cpu_budget())
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "ablations.csv"))
    args = ap.parse_args()

    jobs = [(v, s) for v in args.variants for s in args.seeds]
    print(f"{len(jobs)} ablation cells on {args.workers} workers", flush=True)

    from multiprocessing import Pool
    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_cell, jobs), 1):
            rows.append(r)
            print(f"  [{i}/{len(jobs)}] {r['ablation']:<14} seed={r['seed']} "
                  f"test={r['test_score']:.3f} train={r['train_score']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    agg = df.groupby("ablation", as_index=False).agg(
        n_seeds=("seed", "nunique"),
        test_score=("test_score", "mean"),
        test_se=("test_score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        train_score=("train_score", "mean"),
        test_fail=("test_fail", "mean"),
        test_queries=("test_queries", "mean"),
        test_global=("test_global", "mean"),
        train_q=("train_unique_queries", "mean"),
    ).sort_values("test_score", ascending=False)
    print("\n" + agg.to_string(index=False))
    agg.to_csv(C.RESULTS_DIR / "ablations_summary.csv", index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
