#!/usr/bin/env bash
# Runs the remaining experiment stages back to back, so the CPU quota is never
# idle.  Waits for an in-flight main run to finish first.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642/venv/bin/python}"
export HF_HOME="${HF_HOME:-/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642/cache/hf}"
export ESM_THREADS="${ESM_THREADS:-8}"

# Match the python process itself, not any shell whose command line merely
# mentions it -- `pgrep -f` happily matches the waiting shell and deadlocks.
echo "[$(date +%T)] waiting for any in-flight main run"
while pgrep -u "$USER" -f "^[^ ]*python.* -m experiments\.run_main" >/dev/null; do
  sleep 10
done

echo "[$(date +%T)] ESM-2 embeddings"
$PY -u -m src.data.esm_embeddings --batch-size 256 --components 128 \
    > results/esm_embed.log 2>&1
echo "[$(date +%T)] ESM exit=$?"

echo "[$(date +%T)] ablations"
$PY -u -m experiments.run_ablations > results/run_ablations.log 2>&1
echo "[$(date +%T)] ablations exit=$?"

echo "[$(date +%T)] threshold transfer (scaling.csv already present)"
$PY -u -m experiments.run_scaling --skip-scaling > results/run_transfer.log 2>&1
echo "[$(date +%T)] transfer exit=$?"

echo "[$(date +%T)] trajectory and epistasis analysis"
$PY -u -m src.analysis.trajectories --threshold 0.1 --seed 0 \
    > results/trajectories.log 2>&1
echo "[$(date +%T)] trajectories exit=$?"

echo "[$(date +%T)] ALL REMAINING STAGES COMPLETE"
