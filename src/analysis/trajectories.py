"""Trajectory and epistasis analysis.

Three questions the proposal raised, answered on the exact landscape:

1. **Is the landscape epistatic?**  For every substitution (site, amino acid)
   we measure the spread of its fitness effect across all measured
   backgrounds.  Strong spread = the effect of a mutation depends on the rest
   of the sequence.

2. **Do indirect paths help?**  Our exact enumeration says monotone paths reach
   the same optimum as unrestricted ones almost everywhere, so a *temporary
   loss* should not be needed.  Here we check what the learned policy actually
   does: how often its trajectories dip in fitness, and how often they revert a
   site they previously changed.

3. **Why does greedy fail, if monotone paths exist?**  We compare, from each
   start, the fitness reached by best-improvement hill climbing against the
   exact reachable optimum, and count how many distinct improving moves are
   available at the point where greedy stalls.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src import config as C
from src.analysis.landscape_stats import greedy_ascent
from src.envs.landscape import GB1Landscape, decode
from src.envs.tasks import TaskSet


def epistasis_table(land: GB1Landscape) -> pd.DataFrame:
    """Spread of each substitution's effect in log10 fitness across backgrounds."""
    from src.envs.landscape import STRIDES

    f = land.f_safe(np.arange(C.N_VARIANTS))
    logf = np.where(np.isfinite(f), np.log10(np.maximum(f, 1e-4)), np.nan)
    digits = decode(np.arange(C.N_VARIANTS))  # hoisted: 160k x 4, built once
    rows = []
    for site in range(C.N_SITES):
        by_residue = [np.flatnonzero(digits[:, site] == a) for a in range(C.N_AA)]
        for a in range(C.N_AA):
            for b in range(C.N_AA):
                if a == b:
                    continue
                # All backgrounds with residue `a` at `site`, and their
                # counterparts with `b` substituted in.
                sel = by_residue[a]
                tgt = sel + (b - a) * int(STRIDES[site])
                d = logf[tgt] - logf[sel]
                d = d[np.isfinite(d)]
                if d.size < 50:
                    continue
                rows.append({
                    "site": C.SITES[site], "from_aa": C.AMINO_ACIDS[a],
                    "to_aa": C.AMINO_ACIDS[b], "n_backgrounds": int(d.size),
                    "mean_effect": float(d.mean()), "sd_effect": float(d.std()),
                    "sign_flip_frac": float(min((d > 0).mean(), (d < 0).mean())),
                })
    return pd.DataFrame(rows)


def greedy_stall_analysis(land: GB1Landscape, tasks: TaskSet, threshold: float,
                          n_starts: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    starts = rng.choice(tasks.test, size=min(n_starts, tasks.test.size), replace=False)
    f = land.f_safe(np.arange(C.N_VARIANTS))
    rows = []
    for s in starts:
        path = greedy_ascent(land, threshold, int(s))
        end = path[-1]
        nb = land.neighbours[end].astype(np.int64)
        viable = f[nb] >= threshold
        improving = viable & (f[nb] > f[end])
        # How many improving moves existed at the *first* step, where greedy
        # had to commit to one of them?
        nb0 = land.neighbours[int(s)].astype(np.int64)
        imp0 = (f[nb0] >= threshold) & (f[nb0] > f[int(s)])
        rows.append({
            "start": int(s), "f_start": float(f[int(s)]),
            "f_greedy_end": float(f[end]), "greedy_steps": len(path) - 1,
            "f_opt": tasks.optimum(int(s), threshold),
            "n_improving_at_start": int(imp0.sum()),
            "n_improving_at_stall": int(improving.sum()),
            "stalled_below_opt": bool(f[end] < tasks.optimum(int(s), threshold) - 1e-9),
        })
    return pd.DataFrame(rows)


def policy_trajectories(land: GB1Landscape, tasks: TaskSet, net, threshold: float,
                        n_starts: int = 300, seed: int = 0) -> pd.DataFrame:
    """Replay the learned policy and record the shape of each trajectory."""
    import torch
    from src.envs.mutation_env import STOP_ACTION, MutationEnv, QueryCounter

    rng = np.random.default_rng(seed)
    starts = rng.choice(tasks.test, size=min(n_starts, tasks.test.size), replace=False)
    rows = []
    for s in starts:
        counter = QueryCounter()
        env = MutationEnv(land, counter, threshold=threshold, horizon=tasks.horizon)
        obs, _ = env.reset(int(s))
        for _ in range(env.horizon):
            with torch.no_grad():
                logits, _ = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            a = int(torch.argmax(logits.squeeze(0)).item())
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        rec = env.record
        fs = rec.fitness
        # Measure a dip as a fold-change in fitness, log10(f_after / f_before),
        # so a drop from 5.7 to 0.57 counts the same as one from 0.57 to 0.057.
        # (Raw differences are not comparable across a landscape spanning four
        # orders of magnitude.)
        dips = [float(np.log10(max(fs[i + 1], 1e-6) / max(fs[i], 1e-6)))
                for i in range(len(fs) - 1) if fs[i + 1] < fs[i] - 1e-12]
        rows.append({
            "start": int(s), "f_start": fs[0], "f_end": fs[-1],
            "f_best": rec.best_viable_fitness, "n_steps": rec.n_steps,
            "failed": rec.failed, "stopped": rec.stopped,
            "had_decrease": rec.had_decrease, "had_reversion": rec.had_reversion,
            "n_decreases": len(dips),
            "worst_dip_log10": float(min(dips)) if dips else 0.0,
            "total_dip_log10": float(sum(dips)) if dips else 0.0,
            "f_opt": tasks.optimum(int(s), threshold),
            "path": ">".join(land.variant(p) for p in rec.path),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.1,
                    help="threshold for the headline summary")
    ap.add_argument("--extra-thresholds", type=float, nargs="*",
                    default=[0.01, 0.25, 0.5],
                    help="also profile learned trajectories at these thresholds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None,
                    help="path to a trained PPO checkpoint (default: main run, seed 0)")
    args = ap.parse_args()

    land, tasks = GB1Landscape(), TaskSet()

    print("epistasis ...", flush=True)
    ep = epistasis_table(land)
    ep.to_csv(C.RESULTS_DIR / "epistasis.csv", index=False)

    print("greedy stalls ...", flush=True)
    gs = greedy_stall_analysis(land, tasks, args.threshold)
    gs.to_csv(C.RESULTS_DIR / "greedy_stalls.csv", index=False)

    model = args.model or str(C.MODEL_DIR / "main" / f"ppo_tau{args.threshold}_seed{args.seed}.pt")
    print(f"policy trajectories from {model} ...", flush=True)
    from src.agents.ppo import load
    net, _ = load(model, obs_dim=C.N_SITES * C.N_AA + 3, n_actions=C.N_ACTIONS)
    tr = policy_trajectories(land, tasks, net, args.threshold)
    tr.to_csv(C.RESULTS_DIR / "policy_trajectories.csv", index=False)

    # How does the viability floor change the *shape* of what the policy does?
    # The exact analysis says indirect paths are never required; this measures
    # whether the policy uses them anyway, and whether a tighter floor stops it.
    by_threshold = {}
    for tau in sorted({args.threshold, *(args.extra_thresholds or [])}):
        mp = C.MODEL_DIR / "main" / f"ppo_tau{tau}_seed{args.seed}.pt"
        if not mp.exists():
            print(f"  (no checkpoint for tau={tau}, skipping)")
            continue
        net_t, _ = load(str(mp), obs_dim=C.N_SITES * C.N_AA + 3, n_actions=C.N_ACTIONS)
        d = policy_trajectories(land, tasks, net_t, tau)
        d.to_csv(C.RESULTS_DIR / f"policy_trajectories_tau{tau}.csv", index=False)
        by_threshold[str(tau)] = {
            "frac_with_temporary_decrease": float(d["had_decrease"].mean()),
            "frac_with_reversion": float(d["had_reversion"].mean()),
            "median_worst_dip_log10": float(d["worst_dip_log10"].median()),
            "frac_dip_over_10x": float((d["worst_dip_log10"] < -1.0).mean()),
            "mean_n_decreases": float(d["n_decreases"].mean()),
            "mean_steps": float(d["n_steps"].mean()),
            "frac_failed": float(d["failed"].mean()),
            "frac_at_optimum": float((d["f_best"] >= d["f_opt"] - 1e-9).mean()),
        }
        print(f"  tau={tau}: dip in {100*d['had_decrease'].mean():.0f}% of runs, "
              f"median worst dip {d['worst_dip_log10'].median():.2f} log10 "
              f"({10**d['worst_dip_log10'].median():.2f}x)", flush=True)

    summary = {
        "threshold": args.threshold,
        "by_threshold": by_threshold,
        "epistasis": {
            "n_substitution_pairs": int(len(ep)),
            "median_sd_of_effect_log10": float(ep["sd_effect"].median()),
            "median_mean_effect_log10": float(ep["mean_effect"].median()),
            "frac_pairs_with_sign_flip_over_10pct": float((ep["sign_flip_frac"] > 0.10).mean()),
            "median_sign_flip_frac": float(ep["sign_flip_frac"].median()),
        },
        "greedy": {
            "frac_stalled_below_optimum": float(gs["stalled_below_opt"].mean()),
            "mean_f_greedy_end": float(gs["f_greedy_end"].mean()),
            "mean_f_opt": float(gs["f_opt"].mean()),
            "mean_improving_moves_at_start": float(gs["n_improving_at_start"].mean()),
            "mean_steps": float(gs["greedy_steps"].mean()),
        },
        "policy": {
            "frac_with_temporary_decrease": float(tr["had_decrease"].mean()),
            "frac_with_reversion": float(tr["had_reversion"].mean()),
            "median_worst_dip_log10": float(tr["worst_dip_log10"].median()),
            "frac_dip_over_10x": float((tr["worst_dip_log10"] < -1.0).mean()),
            "mean_n_decreases": float(tr["n_decreases"].mean()),
            "mean_steps": float(tr["n_steps"].mean()),
            "frac_failed": float(tr["failed"].mean()),
            "frac_stopped_early": float(tr["stopped"].mean()),
            "mean_f_best": float(tr["f_best"].mean()),
            "frac_at_optimum": float((tr["f_best"] >= tr["f_opt"] - 1e-9).mean()),
            # Is the policy merely routing every start to one dominant target?
            # If so the task is single-target routing, and what varies across
            # instances is the route rather than the goal.  We report it either
            # way rather than let the headline number imply more diversity than
            # there is.
            "n_distinct_terminal_variants": int(
                tr["path"].str.split(">").str[-1].nunique()),
            "n_distinct_routes": int(tr["path"].nunique()),
            "n_distinct_starts": int(tr["start"].nunique()),
            "modal_terminal_variant": str(
                tr["path"].str.split(">").str[-1].mode().iloc[0]),
            "modal_terminal_share": float(
                tr["path"].str.split(">").str[-1].value_counts(normalize=True).iloc[0]),
        },
    }
    with open(C.RESULTS_DIR / "trajectory_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
