# Design decisions

Short record of the modelling choices, and why. The report's method section
follows this file.

## 1. Oracle

Wu et al. (2016) four-site GB1 landscape (sites V39/D40/G41/V54), fitness =
enrichment ratio with wild type VDGV = 1.0. 149,361 of 160,000 variants were
measured (93.35%); the remaining 10,639 are treated as **unavailable**, never
imputed. ProteinGym's `SPG1_STRSG_Wu_2016` reproduces these values exactly
(max abs. difference 8.9e-16), so we use the eLife source, which also contains
the wild type.

## 2. What the exact enumeration told us (and how it changed the plan)

Because the landscape is enumerable we computed, exactly, for each viability
threshold tau:

* the viable subgraph and the set reachable from any start by viable
  single-substitution paths;
* `f*_reach(s, tau, H)`: the best fitness attainable from start `s`;
* `f*_mono(s, tau, H)`: the best fitness attainable by a path that never
  decreases fitness.

**Result: `f*_mono == f*_reach` for 98-100% of viable starts at every tau.**
Temporarily deleterious ("indirect") paths are almost never *required* on this
landscape under a viability floor. This refutes the specific hypothesis in our
proposal.

What *is* true: strict best-improvement hill climbing fails from 66% of viable
starts (median terminal fitness 7.15 against a reachable optimum of 8.76), and
from the wild type it stalls at IWGF (5.77). So the hard part is **choosing
among improving moves under a limited measurement budget**, not deciding when
to accept a loss. We re-centred the study on that question and report the
refutation as a result.

**A twist we only found later.** The trained policy takes indirect routes
anyway, in 95% of its trajectories, with a median worst step cutting fitness to
0.61x its previous value. It does so because the detour is *shorter*: the
direct route to the optimum passes through epistatically poor intermediates,
and the dense log-fitness reward telescopes, so interior dips are free. As tau
rises those dips start hitting the floor, and the policy compensates by
backtracking -- the fraction of trajectories containing a reversion triples
from 21% to 61%. See `src/analysis/trajectories.py`.

## 2b. A design flaw worth recording

We made the viability constraint a floor on *the same scalar we maximise*.
That turns out to make the constraint non-binding for any monotone searcher:
every start has `f >= 0.5`, a hill climber never descends, so it never reaches
a floor at or below 0.5. AdaLead's 300 held-out episodes are **bit-identical**
at tau = 0.01 and tau = 0.5.

So the tau sweep does not test "methods under weak and strong constraints". It
tests how much lineage-death risk a blind-committing policy can absorb, which
is a narrower claim. A sweep that varied difficulty for every method would
need starts *below* the threshold band, or a constraint on a *separate*
measurement (stability, expression) from the objective -- which is what
viability actually is in a laboratory.

## 3. The sequential decision problem

A single variant can be named in one shot; what cannot be named in one shot is
a *lineage*. We model the regime in which a design must be carried forward as
a physical construct:

* **Commit**: apply one substitution to the current variant and carry it
  forward. If the result is non-viable (`f < tau`) or unmeasured, the lineage
  dies and the episode ends in failure.
* **Probe**: measure a neighbouring variant without carrying it forward.
  Costs one oracle query, carries no risk.

This is what makes the problem sequential: the reachable design space depends
on the path taken, and a commit is irreversible within an episode. At
tau = 0.5, only 5,819 of 149,361 measured variants are reachable from the wild
type at all.

Every method -- RL and baseline alike -- operates under this same interface,
the same horizon, the same threshold, and the same query accounting.

## 4. Task distribution, not a single instance

Starting from the wild type alone is a single search instance, where a learned
policy has nothing to amortise over. We instead define a **distribution of
start states**:

    S = { x : measured, 0.5 <= f(x) <= 1.0 },  |S| = 2179

("functional, but no better than wild type" -- the realistic engineering
starting point). S is split 70/30 into disjoint train and test sets. Policies
are trained on train starts and evaluated on **held-out** test starts. This is
the setting in which a learned policy can beat per-instance search: it pays its
training cost once and amortises it.

## 5. Query accounting

One oracle query = one evaluation of `f` on a variant not already in the run's
cache. Probes and commits both count. A single cache is shared within a run by
every method. We report:

* **evaluation queries per episode** -- the deployment cost, and the x-axis of
  the main figure;
* **training queries** -- reported separately and never hidden; for PPO this is
  the dominant cost, and the amortisation argument stands or falls on it.

## 6. Parameters, and how they were chosen

| Parameter | Value | How chosen |
|---|---|---|
| Horizon `H` | 8 | 2x the maximum Hamming distance (4), so indirect routes are representable. Fixed a priori, not tuned. |
| Thresholds `tau` | 0.01, 0.1, 0.25, 0.5 | Chosen from the exact enumeration (Sec. 2) so the viable neighbourhood degree spans 55 -> 22 of 76, i.e. weak to strong. Every start in S is viable at every tau. |
| Start pool bounds | [0.5, 1.0] | Fixed a priori from the definition "functional, not better than wild type". |
| Everything else | see `results/hyperparameters.json` | Tuning protocol and trial counts recorded there. |
