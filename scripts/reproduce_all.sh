#!/usr/bin/env bash
# Full pipeline. About one hour on 24 CPU cores. No GPU required.
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-24}"

echo "== 1. landscape and task split =="
python -m src.data.prepare_gb1
python -m src.envs.tasks
python -m src.analysis.landscape_stats

echo "== 2. consistency checks =="
python -m tests.test_env_equivalence

echo "== 3. hyper-parameter search (60 trials; skip with SKIP_TUNE=1) =="
if [ "${SKIP_TUNE:-0}" != "1" ]; then
  python -m experiments.tune_ppo --stage 1 --seeds 0 1 --workers "$W"
  python -m experiments.tune_ppo --stage 2 --seeds 0 1 2 --workers "$W"
fi

echo "== 4. ESM-2 embeddings for the representation ablation (slow; SKIP_ESM=1 to skip) =="
if [ "${SKIP_ESM:-0}" != "1" ]; then
  python -m src.data.esm_embeddings --batch-size 512 --components 128
fi

echo "== 5. main comparison, scaling, transfer, ablations =="
python -m experiments.run_main      --workers "$W"
python -m experiments.run_scaling   --workers "$W"
python -m experiments.run_ablations --workers "$W"

echo "== 6. trajectory, epistasis and representation analysis =="
python -m src.analysis.trajectories --threshold 0.1 --seed 0
if [ "${SKIP_ESM:-0}" != "1" ]; then
  python -m src.analysis.representation_probe
fi

echo "== 7. figures and tables =="
python -m experiments.make_figures
python -m experiments.make_tables

echo "done: results/ figures/ report/generated/"
