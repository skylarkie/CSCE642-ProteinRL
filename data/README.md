# data/

`gb1_landscape.npz` and `tasks.npz` are **generated**, not committed:

```bash
bash scripts/download_data.sh      # fetches the public source files
python -m src.data.prepare_gb1     # -> gb1_landscape.npz   (1.2 MB)
python -m src.envs.tasks           # -> tasks.npz           (small)
```

`gb1_landscape.npz` holds a float64 array of length 160,000 (NaN where the
variant was never measured) plus a boolean `measured` mask. `tasks.npz` holds
the start pool, the train/test split and the exact per-start reachable optimum
for each viability threshold.

Both are deterministic functions of the public source data and the fixed seeds
in `src/envs/tasks.py`, so regenerating them reproduces the committed results
exactly.
