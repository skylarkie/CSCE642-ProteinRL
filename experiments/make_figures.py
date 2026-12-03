"""Build every figure in the report from the saved result tables.

`--format png` writes the same figures as images, for visually checking label
collisions and overflow that a colour validator cannot catch.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config as C
from src.analysis.plotting import GRID, INK, INK2, MUTED, SLOTS, finish, style_for, use_style

SUFFIX = "pdf"

BASELINE_ORDER = ["adalead", "anneal", "greedy", "greedy_restart", "random_screen", "random"]
PROBE_METHODS = ["ppo_probe1", "ppo_probe2", "ppo_probe4", "ppo_probe8",
                 "ppo_probe16", "ppo_probe32", "ppo_probe76"]


def _load_main():
    from src.evaluate import summarise
    df = pd.read_csv(C.RESULTS_DIR / "main_episodes.csv.gz")
    return df, summarise(df)


# ------------------------------------------------------------------ figure 1
def fig_query_efficiency(summ: pd.DataFrame):
    import matplotlib.pyplot as plt

    taus = sorted(summ["threshold"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
    for ax, tau in zip(axes.ravel(), taus):
        t = summ[summ["threshold"] == tau]
        for m in BASELINE_ORDER:
            d = t[t["method"] == m].sort_values("queries_mean")
            d = d[d["queries_mean"] > 0]
            if d.empty:
                continue
            st = style_for(m)
            ax.errorbar(d["queries_mean"], d["score_mean"], yerr=d["score_se"],
                        color=st["color"], marker=st["marker"], ms=st["ms"],
                        lw=1.4, capsize=1.6, elinewidth=0.7, label=st["label"])
        # policy-guided screening sweep
        d = t[t["method"].isin(PROBE_METHODS)].sort_values("queries_mean")
        if not d.empty:
            st = style_for("ppo_probe")
            ax.errorbar(d["queries_mean"], d["score_mean"], yerr=d["score_se"],
                        color=st["color"], marker=st["marker"], ms=st["ms"], ls="--",
                        lw=1.3, capsize=1.6, elinewidth=0.7, label=st["label"])
        d = t[t["method"] == "ppo"]
        if not d.empty:
            st = style_for("ppo")
            ax.errorbar(d["queries_mean"], d["score_mean"], yerr=d["score_se"],
                        color=st["color"], marker="*", ms=14, ls="none",
                        capsize=2, elinewidth=0.8, label=st["label"], zorder=6)
            ax.annotate("PPO", (float(d["queries_mean"].iloc[0]), float(d["score_mean"].iloc[0])),
                        textcoords="offset points", xytext=(4, -11),
                        fontsize=7.5, color=SLOTS[0], fontweight="bold")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.05)
        finish(ax, title=f"$\\tau$ = {tau}")
    for ax in axes[1]:
        ax.set_xlabel("oracle queries per design campaign")
    for ax in axes[:, 0]:
        ax.set_ylabel("normalised score")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("A trained policy reaches better variants with two orders of magnitude fewer measurements",
                 x=0.012, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(C.FIGURE_DIR / f"fig1_query_efficiency.{SUFFIX}")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2
def fig_amortisation(summ: pd.DataFrame):
    import matplotlib.pyplot as plt

    sc = pd.read_csv(C.RESULTS_DIR / "scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # (a) Score against training *steps*.  Plotting it against unique variants
    # measured would be misleading: that quantity barely moves (see the note on
    # the panel), so the curve would look like a cliff in measurement cost when
    # the real variable is optimisation.
    ax = axes[0]
    g = sc.groupby("total_steps", as_index=False).agg(
        q=("train_unique_queries", "mean"),
        s=("test_score", "mean"),
        se=("test_score", lambda x: x.std(ddof=1) / np.sqrt(len(x))))
    ax.errorbar(g["total_steps"], g["s"], yerr=g["se"], color=SLOTS[0],
                marker="o", ms=4, lw=1.6, capsize=2, elinewidth=0.7)
    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.12)
    ax.axhline(0.9, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.annotate("score 0.9", xy=(0.015, 0.9), xycoords=("axes fraction", "data"),
                fontsize=6, color=MUTED, ha="left", va="bottom")
    ax.annotate(f"unique variants measured stays in\n"
                f"{g['q'].min():,.0f}--{g['q'].max():,.0f} throughout\n"
                f"({g['q'].max()/149361:.0%} of the landscape)",
                xy=(0.97, 0.03), xycoords="axes fraction", fontsize=6,
                color=INK2, ha="right", va="bottom")
    finish(ax, "PPO training steps", "normalised score (test)",
           "(a) Quality comes from optimisation,\nnot from measuring more")

    # (b) break-even: cumulative oracle cost against number of campaigns
    ax = axes[1]
    t = summ[summ["threshold"] == 0.1]
    ppo = t[t["method"] == "ppo"].iloc[0]
    train_q = float(pd.read_csv(C.RESULTS_DIR / "main_episodes.csv.gz",
                                usecols=["threshold", "train_unique_queries"])
                    .query("threshold == 0.1")["train_unique_queries"].mean())
    n_max = 100
    n = np.arange(0, n_max + 1)
    ax.plot(n, (train_q + n * ppo["queries_mean"]) / 1000, color=SLOTS[0], lw=2.0,
            label=f"PPO ({train_q:,.0f} once, then {ppo['queries_mean']:.1f} each)")

    # AdaLead and annealing cost almost the same per campaign, so their lines
    # would sit on top of each other: show the strongest baseline and the
    # cheapest one, which bracket the rest.
    best = t[t["method"].isin(BASELINE_ORDER)]
    best_m = best.loc[best["score_mean"].idxmax(), "method"]
    for m in [best_m, "greedy"]:
        d = t[t["method"] == m].sort_values("queries_mean")
        q = float(d["queries_mean"].iloc[-1])
        st = style_for(m)
        ax.plot(n, n * q / 1000, color=st["color"], lw=1.5, ls=":",
                label=f"{st['label']} ({q:,.0f} each, never matches PPO)")
        cross = train_q / (q - ppo["queries_mean"])
        if cross <= n_max:
            ax.plot([cross], [(train_q + cross * ppo["queries_mean"]) / 1000],
                    marker="o", ms=5, mfc="white", mec=st["color"], mew=1.4, zorder=5)
            ax.annotate(f"{cross:.0f}", (cross, (train_q + cross * ppo['queries_mean']) / 1000),
                        textcoords="offset points", xytext=(3, -10),
                        fontsize=6.5, color=st["color"], fontweight="bold")
    ax.set_xlim(0, n_max)
    ax.set_ylim(0, 60)
    finish(ax, "design campaigns run", "cumulative oracle queries (thousands)",
           "(b) Training pays for itself\nafter ~18 campaigns")
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / f"fig2_amortisation.{SUFFIX}")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def fig_landscape():
    import matplotlib.pyplot as plt

    stats = json.load(open(C.RESULTS_DIR / "landscape_stats.json"))
    gs = pd.read_csv(C.RESULTS_DIR / "greedy_stalls.csv")
    ep = pd.read_csv(C.RESULTS_DIR / "epistasis.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))

    # (a) How much of the landscape survives the constraint.  "Reachable from
    # the wild type" is within 0.1% of "viable" at every threshold, so plotting
    # both would just hide one line behind the other; we state it instead.
    ax = axes[0]
    rows = [r for r in stats["rows"] if r["tau"] > 0]
    tau = [r["tau"] for r in rows]
    ax.plot(tau, [r["n_viable"] for r in rows], color=SLOTS[0], marker="o", ms=3.5,
            label="viable variants")
    ax.plot(tau, [r["n_local_optima_reachable"] for r in rows], color=SLOTS[3],
            marker="^", ms=3.5, label="local optima")
    worst = min(r["n_reachable"] / r["n_viable"] for r in rows)
    ax.annotate(f"$\\geq${worst:.1%} of viable variants\nare reachable from the\n"
                f"wild type at every $\\tau$",
                xy=(0.46, 0.62), xycoords="axes fraction", fontsize=5.6, color=INK2,
                va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(fontsize=6, loc="lower left")
    finish(ax, r"viability threshold $\tau$", "variants",
           "(a) The constraint shrinks\nthe feasible space")

    # (b) greedy stalls well below the reachable optimum
    ax = axes[1]
    ax.hist(gs["f_greedy_end"], bins=30, color=SLOTS[3], alpha=0.85,
            label="greedy endpoint")
    ax.axvline(gs["f_opt"].mean(), color=SLOTS[0], lw=1.8,
               label=f"reachable optimum ({gs['f_opt'].mean():.2f})")
    stalled = gs["stalled_below_opt"].mean()
    ax.annotate(f"stalls short of it\nin {stalled:.0%} of starts",
                xy=(0.03, 0.56), xycoords="axes fraction", fontsize=5.8, color=INK2,
                va="top")
    ax.legend(fontsize=6, loc="upper left")
    finish(ax, "fitness reached", "held-out starts",
           "(b) Greedy stalls below\nwhat is reachable")

    # (c) epistasis: spread of each substitution's effect across backgrounds
    ax = axes[2]
    ax.hist(ep["sd_effect"], bins=40, color=SLOTS[2], alpha=0.9)
    ax.axvline(ep["sd_effect"].median(), color=INK, lw=1.2, ls="--",
               label=f"median {ep['sd_effect'].median():.2f}")
    ax.legend(fontsize=6)
    finish(ax, "s.d. of effect ($\\log_{10}$ fitness)", "substitution pairs",
           "(c) Effects depend strongly\non background")
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / f"fig3_landscape.{SUFFIX}")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4
def fig_ablations():
    import matplotlib.pyplot as plt

    df = pd.read_csv(C.RESULTS_DIR / "ablations.csv")
    g = df.groupby("ablation", as_index=False).agg(
        test=("test_score", "mean"),
        test_se=("test_score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        train=("train_score", "mean"),
    ).sort_values("test", ascending=True)

    g["fail"] = df.groupby("ablation")["test_fail"].mean().reindex(g["ablation"]).values

    pretty = {"onehot_dense": "one-hot + dense\n(main config)", "terminal": "terminal reward",
              "no_penalty": "no failure penalty", "masked": "oracle viability mask",
              "esm2": "frozen ESM-2 state", "small_train": "1/5 of training starts"}
    labels = [pretty.get(a, a) for a in g["ablation"]]
    y = np.arange(len(g))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)

    # (a) Score. Every configuration lands between 0.96 and 1.00, so bars from
    # zero would be six identical rectangles. A dot plot on a zoomed axis shows
    # the differences without implying length-from-zero.
    ax = axes[0]
    ax.hlines(y, g["test"], g["train"], color=GRID, lw=1.2, zorder=1)
    ax.errorbar(g["test"], y, xerr=g["test_se"], ls="none", marker="o", ms=5,
                color=SLOTS[0], ecolor=INK2, elinewidth=0.8, capsize=2,
                label="held-out starts", zorder=3)
    ax.plot(g["train"], y, ls="none", marker="o", ms=4, mfc="white",
            mec=SLOTS[1], mew=1.3, label="training starts", zorder=2)
    ax.set_yticks(y, labels, fontsize=6.5)
    lo = float(min((g["test"] - g["test_se"]).min(), g["train"].min())) - 0.004
    ax.set_xlim(lo, 1.006)
    for yi, v in zip(y, g["test"]):
        ax.text(v, yi + 0.26, f"{v:.3f}", ha="center", fontsize=6, color=INK2)
    ax.legend(fontsize=6, loc="upper left", borderaxespad=0.3)
    finish(ax, "normalised score", None, "(a) Score barely separates them")

    # (b) Failure rate. This is where the configurations actually differ, and
    # it is a rate on [0, 1], so bars from zero are the right mark.
    ax = axes[1]
    colors = [SLOTS[7] if a == "no_penalty" else SLOTS[0] for a in g["ablation"]]
    ax.barh(y, g["fail"], color=colors, height=0.6)
    for yi, v in zip(y, g["fail"]):
        ax.text(v + 0.02, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, 1.12)
    ax.annotate("reaches the optimum,\nthen kills the lineage",
                xy=(0.62, 0.22), xycoords="axes fraction", fontsize=6,
                color=SLOTS[7], va="top")
    finish(ax, "fraction of campaigns whose lineage died", None,
           "(b) Only the failure rate does")
    fig.suptitle(r"Ablations at $\tau$ = 0.1, 5 seeds", x=0.012, ha="left",
                 fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(C.FIGURE_DIR / f"fig4_ablations.{SUFFIX}")
    plt.close(fig)


# ------------------------------------------------------------------ figure 5
def fig_transfer():
    import matplotlib.pyplot as plt

    tr = pd.read_csv(C.RESULTS_DIR / "threshold_transfer.csv")
    piv = tr.pivot_table(index="train_tau", columns="test_tau", values="test_score")
    fail = tr.pivot_table(index="train_tau", columns="test_tau", values="test_fail")

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.6))
    for ax, data, name, cmap in ((axes[0], piv, "normalised score", "Blues"),
                                 (axes[1], fail, "failure rate", "Oranges")):
        # Stretch each ramp over the range actually present.  Pinning the score
        # panel to [0, 1] would render every cell the same dark blue and the
        # colour would carry no information at all.
        lo, hi = float(np.nanmin(data.values)), float(np.nanmax(data.values))
        pad = max(0.02, 0.05 * (hi - lo))
        im = ax.imshow(data.values, cmap=cmap, vmin=max(0.0, lo - pad), vmax=hi + pad)
        ax.set_xticks(range(len(data.columns)), [f"{c:g}" for c in data.columns], fontsize=7)
        ax.set_yticks(range(len(data.index)), [f"{i:g}" for i in data.index], fontsize=7)
        c0, c1 = im.get_clim()
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > c0 + 0.6 * (c1 - c0) else INK)
        ax.grid(False)
        finish(ax, r"evaluation $\tau$", r"training $\tau$", name)
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / f"fig5_transfer.{SUFFIX}")
    plt.close(fig)


def main(fmt: str = "pdf"):
    use_style()
    global SUFFIX
    SUFFIX = fmt
    df, summ = _load_main()
    summ.to_csv(C.RESULTS_DIR / "main_summary.csv", index=False)

    made = []
    for name, fn, needs in (
        ("fig1_query_efficiency", lambda: fig_query_efficiency(summ), []),
        ("fig2_amortisation", lambda: fig_amortisation(summ), ["scaling.csv"]),
        ("fig3_landscape", fig_landscape, ["greedy_stalls.csv", "epistasis.csv"]),
        ("fig4_ablations", fig_ablations, ["ablations.csv"]),
        ("fig5_transfer", fig_transfer, ["threshold_transfer.csv"]),
    ):
        missing = [f for f in needs if not (C.RESULTS_DIR / f).exists()]
        if missing:
            print(f"  skip {name}: missing {missing}")
            continue
        fn()
        made.append(name)
        print(f"  wrote figures/{name}.{SUFFIX}")
    print(f"\n{len(made)} figures in {C.FIGURE_DIR}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="pdf",
                    help="pdf for the report; png to eyeball the result")
    main(ap.parse_args().format)
