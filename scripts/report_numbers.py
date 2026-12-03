"""Print every number the report's prose asserts, so the text can be checked
against the data in one pass.  Not part of the pipeline; a writing aid.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C                      # noqa: E402
from src.evaluate import summarise               # noqa: E402

df = pd.read_csv(C.RESULTS_DIR / "main_episodes.csv.gz")
summ = summarise(df)
BASE = ["adalead", "anneal", "greedy", "greedy_restart", "random_screen", "random"]
PROBE = [f"ppo_probe{k}" for k in (1, 2, 4, 8, 16, 32, 76)]

print("=" * 78)
print("PPO vs best baseline, per threshold")
print("=" * 78)
for tau in sorted(summ.threshold.unique()):
    t = summ[summ.threshold == tau]
    p = t[t.method == "ppo"].iloc[0]
    b = t[t.method.isin(BASE)]
    bb = b.loc[b.score_mean.idxmax()]
    print(f"tau={tau:<5} PPO {p.score_mean:.4f}+-{p.score_se:.4f} "
          f"q={p.queries_mean:5.2f} glob={100*p.global_mean:5.1f}% fail={p.fail_mean:.4f} "
          f"|| best={bb.method:<14} {bb.score_mean:.4f}+-{bb.score_se:.4f} "
          f"q={bb.queries_mean:7.1f} glob={100*bb.global_mean:5.1f}% "
          f"|| speedup {bb.queries_mean/p.queries_mean:5.0f}x  gap {p.score_mean-bb.score_mean:+.4f}")

print()
print("=" * 78)
print("probe-width sweep at tau=0.1  (is it monotone?)")
print("=" * 78)
t = summ[(summ.threshold == 0.1) & (summ.method.isin(["ppo"] + PROBE))].copy()
t["k"] = t.method.str.replace("ppo_probe", "", regex=False).replace("ppo", "0").astype(int)
t = t.sort_values("k")
prev = None
mono = True
for _, r in t.iterrows():
    flag = ""
    if prev is not None and r.score_mean > prev + 1e-9:
        flag = "  <-- goes UP"
        mono = False
    prev = r.score_mean
    print(f"  k={r.k:<3} q={r.queries_mean:7.2f} score={r.score_mean:.4f}+-{r.score_se:.4f} "
          f"glob={100*r.global_mean:5.1f}%{flag}")
print(f"  monotonically decreasing in k? {mono}")
print(f"  cost ratio worst/best: {t.queries_mean.max()/t.queries_mean.min():.0f}x")

print()
print("=" * 78)
print("greedy saturation at tau=0.1")
print("=" * 78)
g = summ[(summ.threshold == 0.1) & (summ.method == "greedy")].sort_values("budget")
print(g[["budget", "queries_mean", "score_mean"]].to_string(index=False))

print()
print("=" * 78)
print("random walk failure rate at tau=0.1")
print("=" * 78)
r = summ[(summ.threshold == 0.1) & (summ.method == "random")]
print(f"  fail rate {r.fail_mean.max():.4f}, queries {r.queries_mean.max():.2f}")

print()
print("=" * 78)
print("training cost / break-even at tau=0.1")
print("=" * 78)
tq = df.query("threshold == 0.1")["train_unique_queries"].mean()
p = summ[(summ.threshold == 0.1) & (summ.method == "ppo")].iloc[0]
b = summ[(summ.threshold == 0.1) & (summ.method.isin(BASE))]
bb = b.loc[b.score_mean.idxmax()]
n_star = tq / (bb.queries_mean - p.queries_mean)
print(f"  train queries {tq:,.0f}   PPO/campaign {p.queries_mean:.2f}   "
       f"best baseline/campaign {bb.queries_mean:,.1f}")
print(f"  break-even at n = {n_star:.1f} campaigns")
print(f"  training measured {tq/149361:.1%} of the measured landscape")

for name, path in (("scaling", "scaling.csv"), ("transfer", "threshold_transfer.csv"),
                   ("ablations", "ablations.csv")):
    f = C.RESULTS_DIR / path
    if not f.exists():
        print(f"\n[{name}: {path} not present yet]")
        continue
    print()
    print("=" * 78)
    print(name)
    print("=" * 78)
    d = pd.read_csv(f)
    if name == "scaling":
        print(d.groupby("total_steps").agg(
            q=("train_unique_queries", "mean"), score=("test_score", "mean"),
            sd=("test_score", "std"), glob=("test_global", "mean")).round(4).to_string())
    elif name == "transfer":
        print("score (rows=train tau, cols=eval tau)")
        print(d.pivot_table(index="train_tau", columns="test_tau",
                            values="test_score").round(3).to_string())
        print("\nfailure rate")
        print(d.pivot_table(index="train_tau", columns="test_tau",
                            values="test_fail").round(3).to_string())
    else:
        print(d.groupby("ablation").agg(
            test=("test_score", "mean"),
            se=("test_score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
            train=("train_score", "mean"), fail=("test_fail", "mean"),
            q=("test_queries", "mean"), glob=("test_global", "mean")
        ).round(4).sort_values("test", ascending=False).to_string())

f = C.RESULTS_DIR / "trajectory_summary.json"
if f.exists():
    print()
    print("=" * 78)
    print("trajectories / epistasis")
    print("=" * 78)
    print(json.dumps(json.load(open(f)), indent=2))
