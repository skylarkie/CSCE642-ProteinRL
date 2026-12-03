# 5-minute video script

Written for: the two of us to record from. Target 4:45–5:00. Upload to YouTube
as **Unlisted**, then paste the URL into the box at the top of `report.tex`.

Suggested split: Yifan takes slides 1–4, Kimia takes 5–8, either closes.

---

## Slide 1 — Title (0:00–0:20)

> "RL-Guided Protein Mutation Planning under Viability Constraints. Yifan Zhang
> and Kimia Mirhosseini, CSCE 642.
>
> The question: when you're engineering a protein and every intermediate has to
> stay alive, is it worth learning a policy instead of just searching?"

## Slide 2 — Why this is sequential (0:20–1:05)

*Show: a lineage VDGV → ... → FWAA, with one intermediate greyed out as "dead".*

> "Most ML protein design is one-shot: score a lot of sequences, pick the best.
> But in directed evolution you don't conjure a sequence — you build it up one
> substitution at a time, and each intermediate has to be a protein that works,
> because the next round of mutagenesis happens on that intermediate.
>
> So we model two operations. **Probe**: measure a neighbour, costs one
> measurement, no risk. **Commit**: actually adopt the substitution. If the
> result is below the viability threshold, the lineage dies.
>
> That's what makes it sequential: a commit is irreversible, and what you can
> reach next depends on what you committed to. Concretely — at our strictest
> threshold, only about 5,800 of 149,000 measured variants are reachable from
> wild type at all."

## Slide 3 — The testbed (1:05–1:35)

*Show: 4 sites on GB1, 20^4 grid, coverage number.*

> "We use the four-site GB1 landscape from Wu et al. 2016 — 149,361 of the
> 160,000 possible variants actually measured in the lab. We cross-checked it
> against ProteinGym and it matches to machine precision.
>
> We picked something this small on purpose: because it's fully enumerable, we
> can compute the exact best fitness reachable from any starting variant by any
> viable path. That gives us ground truth, which protein design papers almost
> never have."

## Slide 4 — We were wrong (1:35–2:20)  ← *the honest moment; don't rush it*

*Show: Figure 3.*

> "And the first thing that ground truth did was refute our own proposal.
>
> We'd hypothesised that viability constraints would make *indirect* paths
> necessary — trajectories that take a temporary hit in fitness to unlock a
> better variant later. We checked exactly. They're not: monotonically
> improving paths reach the same optimum as unrestricted ones from basically
> every viable start.
>
> But greedy hill climbing still fails, from about 60% of starts. From wild
> type it stalls at fitness 5.8 when 8.8 is reachable.
>
> So the hard part isn't *when to take a loss*. It's *which improving move to
> take* — because the landscape is strongly epistatic, the steepest local move
> is often the wrong one. That's the problem we actually studied."

## Slide 5 — Setup (2:20–2:50)

*Show: MDP box + the train/test split.*

> "State is the one-hot variant plus remaining budget and current fitness. 76
> substitutions plus STOP. Horizon 8. Dense log-fitness shaping with a death
> penalty. Crucially, **no action masking** — the agent isn't told which moves
> are viable, because finding that out would cost 76 measurements, which is the
> whole thing we're trying to avoid.
>
> And we train on one set of starting variants and test on a disjoint set, so
> there's something to actually generalise to."

## Slide 6 — Main result (2:50–3:40)

*Show: Figure 1.*

> "Here's the headline. X-axis is measurements per design campaign, log scale.
> Y-axis is score against the exact reachable optimum.
>
> The baselines — greedy, annealing, AdaLead-style — climb as you give them
> more budget. Greedy flatlines around 270 measurements: that's it hitting a
> local optimum and stopping.
>
> The PPO policy is the star, bottom left. It reaches the global optimum of the
> landscape from 99.7% of *held-out* starting variants, using about six
> measurements. The best baseline needs around a thousand and still scores
> lower. That's roughly a 160× gap in deployment cost."

## Slide 7 — Two things that keep us honest (3:40–4:25)

*Show: Figure 2b (break-even) and Table 3 (probe sweep).*

> "Two caveats we want to be upfront about.
>
> First, training isn't free — about 18,000 measurements. We counted them.
> Break-even is around twenty campaigns. For a one-off design problem, don't
> train a policy. For an ongoing programme on the same protein, it pays off
> enormously.
>
> Second, a negative result that we think is the most interesting thing we
> found. The obvious hybrid — probe the policy's top-k suggestions, commit to
> the best viable one — makes it *worse*, monotonically. Because committing to
> the best probed neighbour is a greedy rule, and that's exactly the trap the
> policy had learned to avoid. It tells us what's being learned is the
> *ordering decision*, not just a good proposal distribution."

## Slide 8 — What this does and doesn't show (4:25–5:00)

> "The limit of the claim: the policy generalises across *starting variants*,
> not across *landscapes*. It measured about 12% of GB1 during training and
> effectively learned a routing policy for this protein. Nothing here says it
> transfers to a new protein, and we didn't test that.
>
> So the honest statement is: given a fixed landscape where you'll run many
> campaigns, a learned policy amortises measurement cost extremely well. Next
> steps are a learned surrogate oracle instead of a lookup table, and a bigger
> assay where memorising the landscape isn't possible.
>
> Code and the full report are linked. Thanks."

---

## Recording checklist

- [ ] Figures exported at 300 dpi (already are) — don't screenshot the PDF at
      low zoom.
- [ ] Say the numbers that are in the report, not rounded differently.
- [ ] Keep slide 4 (the refutation) — it is the part graders are most likely to
      reward, and cutting it for time would be the wrong trade.
- [ ] Upload as **Unlisted**, not Private (Private = graders can't open it).
- [ ] Put the URL in `report.tex` and recompile before submitting.
