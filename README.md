# RL-Guided Protein Mutation Planning under Viability Constraints

Course project, CSCE 642 (Deep Reinforcement Learning).
**Yifan Zhang** (UIN 436002055) and **Kimia Mirhosseini** (UIN 535006760), ECEN.

We study sequential protein mutation planning on the four-site GB1 fitness
landscape of Wu et al. (2016), where every intermediate variant in a mutation
trajectory must stay above a viability threshold. We compare PPO against
greedy, annealing and evolutionary search under identical horizons, viability
rules and oracle-query accounting.

**Headline result.** A PPO policy trained on one set of starting variants
reaches the global optimum of the landscape from 99.7% of *held-out* starting
variants using 6.5 oracle measurements per design campaign (normalised score
0.997 +/- 0.000 over 5 seeds). The strongest search baseline, an AdaLead-style
adaptive greedy search, reaches 0.947 +/- 0.002 using 1,005 measurements per
campaign -- 155x more, for a worse result. The policy's training cost
(~17,900 measurements) is repaid after about 18 campaigns.

**Two results that cut against us**, both reported in full in the paper:
exact enumeration of the landscape *refutes* the indirect-path hypothesis our
proposal was built on; and our viability constraint turns out to be
mathematically non-binding for four of the six baselines, which limits what
the threshold sweep can claim.

See `DESIGN.md` for the modelling decisions and `report/report.pdf` for the
full write-up.

---

## Quick start

```bash
# 1. Environment (Python 3.12; the group-storage path is configurable)
export GB1RL_GROUP_DIR=/path/to/large/scratch     # raw data, model weights, caches
python -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -r requirements.txt

# 2. Data: download the two source files into $GB1RL_GROUP_DIR/data_raw
bash scripts/download_data.sh

# 3. Build the landscape, the task split and the exact per-start optima
python -m src.data.prepare_gb1          # -> data/gb1_landscape.npz
python -m src.envs.tasks                # -> data/tasks.npz
python -m tests.test_env_equivalence    # 15 consistency checks, all must pass

# 4. Reproduce everything (no GPU required; worker count is taken from the
#    cgroup CPU quota, which on a shared cluster is far below `nproc`)
bash scripts/reproduce_all.sh
```

Every figure and table in the report is regenerated from
`results/main_episodes.csv.gz` by `experiments/make_figures.py` and
`experiments/make_tables.py`, so nothing in the paper is transcribed by hand.

## What is where

```
src/
  config.py                  paths, amino-acid alphabet, the four mutable sites
  data/prepare_gb1.py        builds the 160,000-entry lookup landscape
  data/esm_embeddings.py     frozen ESM-2 site embeddings (ablation only)
  envs/landscape.py          the 160,000 x 76 neighbour graph + the oracle
  envs/mutation_env.py       reference environment: probe / commit / viability
  envs/vec_env.py            vectorised copy used for PPO training
  envs/tasks.py              start-state distribution + exact per-start optima
  agents/ppo.py              PPO, and the deployment-time policy wrappers
  baselines/search.py        random, greedy, annealing, AdaLead-style search
  evaluate.py                the single scoring harness every method goes through
  analysis/                  landscape structure, trajectories, plotting style
experiments/
  tune_ppo.py                two-stage hyper-parameter search (60 trials)
  run_main.py                main comparison: 4 thresholds x 5 seeds
  run_scaling.py             training-budget sweep and threshold transfer
  run_ablations.py           reward, masking, representation, training-set size
  make_figures.py            figures/fig*.pdf
  make_tables.py             report/generated/*.tex
tests/test_env_equivalence.py
results/                     all result tables (committed; small)
figures/                     all figures (committed)
report/                      LaTeX source and the compiled PDF
```

## The task in one paragraph

An episode starts at a viable variant and may apply at most `H = 8` single
amino-acid substitutions at four mutable sites (76 substitutions plus STOP).
The agent may **probe** a neighbouring variant — one oracle query, no risk — or
**commit** to a substitution and carry it forward. Committing to a variant
whose measured fitness falls below the viability threshold `tau`, or that was
never measured, ends the episode: the lineage dies. The score is the best
viable fitness reached, normalised by the exact best fitness reachable from
that start within `H` steps, which we compute by breadth-first search over the
enumerated landscape.

## Data sources

| What | Where from | Licence/terms |
|---|---|---|
| GB1 four-site fitness (149,361 variants) | Wu et al. 2016, eLife 5:e16965, Supplementary Dataset 1 | CC BY 4.0 |
| Cross-check of the same assay | ProteinGym v1.1, `SPG1_STRSG_Wu_2016` | MIT |
| ESM-2 `esm2_t12_35M_UR50D` (ablation) | Lin et al. 2023, via Hugging Face | MIT |

`src/data/prepare_gb1.py` verifies that ProteinGym's `DMS_score` reproduces the
eLife fitness column exactly (max absolute difference 8.9e-16) before using it.

## Code reused from other sources

We wrote all of the code in this repository ourselves. Two parts are
reimplementations of published algorithms, and the files say so:

* **PPO** (`src/agents/ppo.py`) follows Schulman et al. (2017), with the usual
  implementation details (GAE, orthogonal initialisation with a small policy
  head gain, advantage normalisation per minibatch, learning-rate annealing,
  gradient clipping) as described in Engstrom et al. (2020). Written from the
  papers; not copied from a repository.
* **AdaLead** (`src/baselines/search.py`) reimplements the adaptive-greedy
  algorithm of Sinai et al. (2020) from the paper's description. We did **not**
  use the FLEXS implementation: its interface proposes batches of sequences
  against a landscape *model* and has no notion of a viability-constrained
  lineage. The three deviations we had to make are listed in the function's
  docstring and in Section 5 of the report.

Third-party libraries used as libraries: NumPy, pandas, SciPy, scikit-learn,
PyTorch, Gymnasium, Matplotlib, Hugging Face Transformers.

## Compute

Everything runs on CPU; no GPU is required. One PPO run is 2 million
environment steps and takes a few minutes on one core, and the pipeline runs
cells in parallel.

**Worker counts come from the cgroup CPU quota, not `nproc`.** On our shared
login node `nproc` reports 96 cores while the session is actually limited to
8, and oversubscribing against that quota made every worker roughly six times
slower without finishing any sooner. `src/config.py:cpu_budget()` reads the
quota and the experiment scripts default to it; override with `--workers`.

On an 8-core budget, expect roughly: main comparison 25 min, scaling and
transfer 35 min, ablations 25 min, ESM-2 embeddings 30 min.

## References

The report's bibliography (`report/references.bib`) has the full list.
