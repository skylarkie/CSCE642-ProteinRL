"""Emit the report's LaTeX tables and a `\newcommand` file of key numbers.

Every quantity quoted in the report comes from here, so the text cannot drift
from the results.  Writes into report/generated/.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src import config as C

OUT = C.REPO_DIR / "report" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

PRETTY = {
    "ppo": r"PPO (policy only)",
    "adalead": r"AdaLead-style",
    "anneal": r"Simulated annealing",
    "greedy": r"Greedy hill climbing",
    "greedy_restart": r"Greedy + restarts",
    "random_screen": r"Random screening",
    "random": r"Random walk",
}
PROBE_METHODS = ["ppo_probe1", "ppo_probe2", "ppo_probe4", "ppo_probe8",
                 "ppo_probe16", "ppo_probe32", "ppo_probe76"]


_DIGIT_WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def tex_name(text: str) -> str:
    """LaTeX control sequences may only contain letters, so spell digits out
    and drop everything else.  `0.1` -> `ZeroOne`, `esm2` -> `EsmTwo`."""
    out = []
    for ch in str(text):
        if ch.isdigit():
            out.append(_DIGIT_WORDS[ch])
        elif ch.isalpha():
            out.append(ch)
    return "".join(out)


def _pm(mean, se, prec=3):
    return f"{mean:.{prec}f}\\,$\\pm$\\,{se:.{prec}f}"


def table_main(summ: pd.DataFrame, macros: dict) -> str:
    """Headline table: every method at its best budget, per threshold."""
    taus = sorted(summ["threshold"].unique())
    lines = [
        r"\begin{tabular}{l r " + " ".join(["r"] * len(taus)) + r"}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Queries} & "
        + " & ".join(rf"$\tau$\,=\,{t:g}" for t in taus) + r" \\",
        r"\midrule",
    ]
    order = ["ppo"] + [m for m in PRETTY if m != "ppo"]
    for m in order:
        cells, qs = [], []
        for t in taus:
            d = summ[(summ["method"] == m) & (summ["threshold"] == t)]
            if d.empty:
                cells.append("--")
                continue
            best = d.loc[d["score_mean"].idxmax()]
            cells.append(_pm(best["score_mean"], best["score_se"]))
            qs.append(best["queries_mean"])
        q = f"{np.mean(qs):,.0f}" if qs else "--"
        bold = r"\textbf{" if m == "ppo" else ""
        close = r"}" if m == "ppo" else ""
        lines.append(f"{bold}{PRETTY[m]}{close} & {q} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]

    for t in taus:
        d = summ[(summ["method"] == "ppo") & (summ["threshold"] == t)].iloc[0]
        key = tex_name(f"{t:g}")
        macros[f"ppoScoreTau{key}"] = f"{d['score_mean']:.3f}"
        macros[f"ppoGlobalTau{key}"] = f"{100*d['global_mean']:.1f}"
        macros[f"ppoQueriesTau{key}"] = f"{d['queries_mean']:.1f}"
    return "\n".join(lines)


def table_budget(summ: pd.DataFrame, macros: dict, tau: float = 0.1) -> str:
    """Score against per-campaign query budget at the primary threshold."""
    t = summ[summ["threshold"] == tau]
    budgets = [16, 64, 256, 1024]
    lines = [
        r"\begin{tabular}{l r " + " ".join(["r"] * len(budgets)) + r"}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Queries used} & "
        + " & ".join(rf"$B$\,=\,{b}" for b in budgets) + r" \\",
        r"\midrule",
    ]
    for m in ["adalead", "anneal", "greedy", "greedy_restart", "random_screen", "random"]:
        d = t[t["method"] == m]
        cells, used = [], []
        for b in budgets:
            r = d[d["budget"] == b]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            cells.append(_pm(r["score_mean"], r["score_se"]))
            used.append(r["queries_mean"])
        lines.append(f"{PRETTY[m]} & {max(used):,.0f} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    p = t[t["method"] == "ppo"].iloc[0]
    lines.append(r"\textbf{PPO (policy only)} & \textbf{"
                 + f"{p['queries_mean']:.1f}" + r"} & \multicolumn{"
                 + str(len(budgets)) + r"}{c}{\textbf{"
                 + _pm(p["score_mean"], p["score_se"]) + r"}} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]

    best = t[t["method"].isin(["adalead", "anneal", "greedy", "greedy_restart",
                               "random_screen", "random"])]
    bb = best.loc[best["score_mean"].idxmax()]
    macros["bestBaselineName"] = PRETTY[bb["method"]]
    macros["bestBaselineScore"] = f"{bb['score_mean']:.3f}"
    macros["bestBaselineQueries"] = f"{bb['queries_mean']:,.0f}"
    macros["ppoSpeedup"] = f"{bb['queries_mean'] / p['queries_mean']:.0f}"
    return "\n".join(lines)


def table_probe(summ: pd.DataFrame, macros: dict, tau: float = 0.1) -> str:
    """Policy-guided screening: more probing makes it worse."""
    t = summ[(summ["threshold"] == tau) & (summ["method"].isin(["ppo"] + PROBE_METHODS))]
    t = t.sort_values("queries_mean")
    lines = [r"\begin{tabular}{l r r r}", r"\toprule",
             r"\textbf{Screening width $k$} & \textbf{Queries} & "
             r"\textbf{Score} & \textbf{Global optimum (\%)} \\", r"\midrule"]
    for _, r in t.iterrows():
        k = "0 (commit directly)" if r["method"] == "ppo" else r["method"].replace("ppo_probe", "")
        lines.append(f"{k} & {r['queries_mean']:.1f} & "
                     f"{_pm(r['score_mean'], r['score_se'])} & "
                     f"{100*r['global_mean']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    worst = t.loc[t["score_mean"].idxmin()]
    macros["probeWorstScore"] = f"{worst['score_mean']:.3f}"
    macros["probeWorstK"] = str(worst["method"]).replace("ppo_probe", "")
    macros["probeWorstScoreK"] = macros["probeWorstK"]
    return "\n".join(lines)



def table_representation(macros: dict) -> str:
    """Can frozen ESM-2 features predict fitness better than one-hot?"""
    r = json.load(open(C.RESULTS_DIR / "representation_probe.json"))
    pretty = {"onehot": "One-hot (additive)",
              "onehot+pair": "One-hot + pairwise interactions",
              "esm2": "Frozen ESM-2 (128 PCA components)"}
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule",
             r"\textbf{Representation} & \textbf{Dims} & \textbf{Spearman} & "
             r"\textbf{NDCG@100} & \textbf{Top-10\% recall} \\", r"\midrule"]
    for k, v in r["models"].items():
        lines.append(f"{pretty.get(k, k)} & {v['n_features']:,} & "
                     f"{v['spearman']:.3f} & {v['ndcg_100']:.3f} & "
                     f"{v['top10pct_recall']:.3f} \\\\")
        macros[f"probe{tex_name(k.title())}Spearman"] = f"{v['spearman']:.3f}"
    lines += [r"\bottomrule", r"\end{tabular}"]
    macros["probeNTest"] = f"{r['n_test']:,}"
    macros["probeNTrain"] = f"{r['n_train']:,}"
    return "\n".join(lines)


def table_ablations(macros: dict) -> str:
    df = pd.read_csv(C.RESULTS_DIR / "ablations.csv")
    pretty = {"onehot_dense": "One-hot state, dense reward (main)",
              "terminal": "Terminal-fitness reward",
              "no_penalty": "No failure penalty",
              "masked": "Ground-truth viability mask",
              "esm2": "Frozen ESM-2 state",
              "small_train": "One fifth of the training starts"}
    g = df.groupby("ablation").agg(
        test=("test_score", "mean"),
        se=("test_score", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
        train=("train_score", "mean"),
        fail=("test_fail", "mean"),
        q=("test_queries", "mean")).reset_index()
    g["ord"] = g["ablation"].map({k: i for i, k in enumerate(pretty)})
    g = g.sort_values("ord")
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule",
             r"\textbf{Configuration} & \textbf{Test} & \textbf{Train} & "
             r"\textbf{Failures} & \textbf{Queries} \\", r"\midrule"]
    for _, r in g.iterrows():
        lines.append(f"{pretty.get(r['ablation'], r['ablation'])} & "
                     f"{_pm(r['test'], r['se'])} & {r['train']:.3f} & "
                     f"{r['fail']:.3f} & {r['q']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    for _, r in g.iterrows():
        macros[f"abl{tex_name(r['ablation'].title())}"] = f"{r['test']:.3f}"
    return "\n".join(lines)


def table_landscape(macros: dict) -> str:
    stats = json.load(open(C.RESULTS_DIR / "landscape_stats.json"))
    rows = [r for r in stats["rows"] if r["tau"] in (0.01, 0.1, 0.25, 0.5)]
    lines = [r"\begin{tabular}{r r r r r r}", r"\toprule",
             r"$\tau$ & Viable & Reachable & Local optima & "
             r"Greedy from WT & $f^\ast$ reachable \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['tau']:g} & {r['n_viable']:,} & {r['n_reachable']:,} & "
                     f"{r['n_local_optima_reachable']} & {r['greedy_fitness']:.2f} & "
                     f"{r['f_best_reachable_unbounded']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    macros["globalBest"] = f"{stats['global_best_fitness']:.2f}"
    macros["globalBestVariant"] = stats["global_best_variant"]
    macros["greedyWTFitness"] = f"{rows[0]['greedy_fitness']:.2f}"
    macros["greedyWTVariant"] = rows[0]["greedy_endpoint"]
    macros["nMeasured"] = f"{stats['n_measured']:,}"
    return "\n".join(lines)


def main():
    from src.evaluate import summarise
    macros: dict[str, str] = {}

    df = pd.read_csv(C.RESULTS_DIR / "main_episodes.csv.gz")
    summ = summarise(df)
    summ.to_csv(C.RESULTS_DIR / "main_summary.csv", index=False)

    tables = {
        "table_main.tex": table_main(summ, macros),
        "table_budget.tex": table_budget(summ, macros),
        "table_probe.tex": table_probe(summ, macros),
        "table_landscape.tex": table_landscape(macros),
    }
    if (C.RESULTS_DIR / "ablations.csv").exists():
        tables["table_ablations.tex"] = table_ablations(macros)
    if (C.RESULTS_DIR / "representation_probe.json").exists():
        tables["table_representation.tex"] = table_representation(macros)

    # Wrapped versions: float + caption + label, so the report just \input them.
    captions = {
        "main": (r"Normalised score (mean\,$\pm$\,s.e. over 5 seeds) at each "
                 r"viability threshold, each method at its best query budget. "
                 r"The query column is the mean number of oracle measurements "
                 r"that method actually used per campaign.", "tab:main", "table*"),
        "budget": (r"Normalised score against per-campaign query budget $B$ at "
                   r"$\tau = 0.1$. The PPO policy commits directly and spends at "
                   r"most $H$ queries, so it occupies a single row.", "tab:budget", "table*"),
        "probe": (r"Policy-guided screening at $\tau = 0.1$: probing the policy's "
                  r"top-$k$ actions and committing to the best viable one. More "
                  r"screening costs more and scores worse.", "tab:probe", "table*"),
        "landscape": (r"Exact structure of the viability-constrained landscape. "
                      r"Greedy is strict best-improvement hill climbing from the "
                      r"wild type; $f^\ast$ is the exactly computed reachable "
                      r"optimum.", "tab:landscape", "table*"),
        "ablations": (r"Ablations at $\tau = 0.1$ (5 seeds, mean\,$\pm$\,s.e.). "
                      r"``Train'' is the same policy scored on training starts; the "
                      r"gap to ``Test'' is the generalisation gap.",
                      "tab:ablations", "table*"),
        "representation": (r"Ridge regression predicting $\log_{10}$ fitness on "
                           r"held-out measured variants. Frozen ESM-2 features beat "
                           r"an additive one-hot model, but lose heavily to an "
                           r"explicit pairwise featurisation of the same four sites.",
                           "tab:representation", "table*"),
    }
    for name in list(tables):
        key = name.replace("table_", "").replace(".tex", "")
        if key not in captions:
            continue
        cap, label, env = captions[key]
        body = ("\\begin{" + env + "}[t]\n\\centering\n\\small\n"
                + tables[name]
                + "\n\\caption{" + cap + "}\n\\label{" + label + "}\n"
                + "\\end{" + env + "}")
        tables[name.replace(".tex", "_wrapped.tex")] = body

    # Scalars used in the prose.
    meta = json.load(open(C.RESULTS_DIR / "tasks_meta.json"))
    macros["nPool"] = f"{meta['n_pool']:,}"
    macros["nTrain"] = f"{meta['n_train']:,}"
    macros["nTest"] = f"{meta['n_test']:,}"
    macros["horizon"] = str(meta["horizon"])
    macros["nEpisodes"] = f"{len(df):,}"
    macros["trainQueries"] = f"{df.query('threshold == 0.1')['train_unique_queries'].mean():,.0f}"
    macros["nEvalStarts"] = str(json.load(open(C.RESULTS_DIR / "main_meta.json"))["n_eval_starts"])

    h1 = json.load(open(C.RESULTS_DIR / "hyperparameter_search.json"))
    h2 = json.load(open(C.RESULTS_DIR / "hyperparameter_search_stage2.json"))
    macros["nTuningTrials"] = str(h1["protocol"]["n_trials_total"] + h2["protocol"]["n_trials_total"])
    macros["nTuningConfigs"] = str(h1["protocol"]["n_configurations"] + h2["protocol"]["n_configurations"])

    if (C.RESULTS_DIR / "trajectory_summary.json").exists():
        ts = json.load(open(C.RESULTS_DIR / "trajectory_summary.json"))
        p_ = ts["policy"]
        macros["policyDecreaseFrac"] = f"{100*p_['frac_with_temporary_decrease']:.0f}"
        macros["policyReversionFrac"] = f"{100*p_['frac_with_reversion']:.0f}"
        macros["policySteps"] = f"{p_['mean_steps']:.1f}"
        macros["policyStopFrac"] = f"{100*p_['frac_stopped_early']:.0f}"
        macros["policyDipFold"] = f"{10**p_['median_worst_dip_log10']:.2f}"
        macros["policyNDecreases"] = f"{p_['mean_n_decreases']:.1f}"
        macros["policyModalTarget"] = str(p_["modal_terminal_variant"])
        macros["policyModalShare"] = f"{100*p_['modal_terminal_share']:.1f}"
        macros["policyDistinctTargets"] = str(p_["n_distinct_terminal_variants"])
        bt = ts.get("by_threshold", {})
        for tau, v in bt.items():
            key = tex_name(tau)
            macros[f"revertTau{key}"] = f"{100*v['frac_with_reversion']:.0f}"
            macros[f"dipTau{key}"] = f"{100*v['frac_with_temporary_decrease']:.0f}"
            macros[f"failTau{key}"] = f"{100*v['frac_failed']:.1f}"
        macros["greedyStallFrac"] = f"{100*ts['greedy']['frac_stalled_below_optimum']:.0f}"
        macros["greedyImprovingMoves"] = f"{ts['greedy']['mean_improving_moves_at_start']:.1f}"
        macros["greedyEndFitness"] = f"{ts['greedy']['mean_f_greedy_end']:.2f}"
        macros["epistasisSD"] = f"{ts['epistasis']['median_sd_of_effect_log10']:.2f}"
        macros["epistasisSignFlip"] = f"{100*ts['epistasis']['median_sign_flip_frac']:.0f}"
        macros["epistasisPairsFlip"] = f"{100*ts['epistasis']['frac_pairs_with_sign_flip_over_10pct']:.0f}"

    if (C.RESULTS_DIR / "scaling.csv").exists():
        sc = pd.read_csv(C.RESULTS_DIR / "scaling.csv")
        g = sc.groupby("total_steps").agg(q=("train_unique_queries", "mean"),
                                          s=("test_score", "mean"))
        hit = g[g["s"] >= 0.9]
        macros["stepsToNinety"] = (f"{int(hit.index[0]):,}" if len(hit) else "more than 2{,}000{,}000")
        macros["queriesToNinety"] = (f"{hit['q'].iloc[0]:,.0f}" if len(hit) else "--")

    for name, body in tables.items():
        (OUT / name).write_text(body + "\n")
        print(f"  wrote report/generated/{name}")

    lines = [r"% Auto-generated by experiments/make_tables.py -- do not edit."]
    for k, v in sorted(macros.items()):
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    (OUT / "macros.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote report/generated/macros.tex ({len(macros)} values)")
    _check_report_macros(set(macros))


def _check_report_macros(defined: set[str]):
    """Fail loudly if report.tex references a generated value we do not emit.

    An undefined macro otherwise surfaces only as a LaTeX error deep in a build
    log, or -- worse -- as a silently missing number in the PDF.  We recognise
    "ours" by naming convention: the generated macros are the only ones in the
    document written in lowerCamelCase.
    """
    tex = C.REPO_DIR / "report" / "report.tex"
    if not tex.exists():
        return
    body = re.sub(r"(?<!\\)%.*", "", tex.read_text())
    used = set(re.findall(r"\\([a-z][A-Za-z]*)", body))
    ours = {m for m in used if any(c.isupper() for c in m)}  # lowerCamelCase
    undefined = sorted(ours - defined - _LATEX_CAMEL_COMMANDS)
    if undefined:
        raise SystemExit(
            "report.tex references macros that make_tables.py does not emit: "
            + ", ".join(undefined))
    unused = sorted(defined - used)
    if unused:
        print(f"  note: {len(unused)} generated values are unused in report.tex")


# Real LaTeX commands that happen to be lowerCamelCase, so the check above does
# not mistake them for ours.
_LATEX_CAMEL_COMMANDS = {
    "bibliographystyle", "newcommand", "includegraphics", "setlength",
    "captionsetup", "columnsep", "maketitle", "bibliography", "tableofcontents",
    "linewidth", "textwidth", "columnwidth", "normalsize", "newpage",
}


if __name__ == "__main__":
    main()
