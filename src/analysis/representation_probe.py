"""Do frozen ESM-2 features carry information that one-hot does not?

The RL ablation answers this indirectly (does the policy get better?). This
answers it directly, with the mutation-effect-prediction metrics ProteinGym
uses – Spearman, NDCG, top-10% recall and MSE – on held-out measured variants.

We fit ridge regression on each representation to predict log-fitness:

  onehot      80 binary features (4 sites x 20 amino acids).  For a four-site
              landscape this is a *complete, lossless* description of the
              variant, so it is an additive (no-epistasis) model.
  onehot+pair 80 features plus all pairwise site-interaction terms, which can
              express the epistasis the additive model cannot.
  esm2        128 PCA components of frozen ESM-2 per-residue hidden states at
              the four mutable positions.

The comparison that matters is esm2 against onehot+pair: if a pretrained
representation is adding anything here, it has to beat an explicit epistatic
featurisation of the same four sites.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from src import config as C
from src.envs.landscape import GB1Landscape, decode


def ndcg(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """NDCG@k with fitness as the (non-negative) gain."""
    gains = np.maximum(y_true, 0.0)
    order = np.argsort(-y_score)[:k]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains[order] * disc).sum())
    ideal = float((np.sort(gains)[::-1][:k] * disc).sum())
    return dcg / ideal if ideal > 0 else float("nan")


def top_k_recall(y_true: np.ndarray, y_score: np.ndarray, frac: float = 0.1) -> float:
    k = max(1, int(round(frac * len(y_true))))
    true_top = set(np.argsort(-y_true)[:k].tolist())
    pred_top = set(np.argsort(-y_score)[:k].tolist())
    return len(true_top & pred_top) / k


def features(kind: str, idx: np.ndarray, emb: np.ndarray | None) -> np.ndarray:
    digits = decode(idx)
    onehot = np.zeros((len(idx), C.N_SITES * C.N_AA), dtype=np.float32)
    rows = np.arange(len(idx))[:, None]
    onehot[rows, np.arange(C.N_SITES)[None, :] * C.N_AA + digits] = 1.0
    if kind == "onehot":
        return onehot
    if kind == "onehot+pair":
        blocks = [onehot]
        for i in range(C.N_SITES):
            for j in range(i + 1, C.N_SITES):
                a = onehot[:, i * C.N_AA:(i + 1) * C.N_AA]
                b = onehot[:, j * C.N_AA:(j + 1) * C.N_AA]
                blocks.append((a[:, :, None] * b[:, None, :]).reshape(len(idx), -1))
        return np.concatenate(blocks, axis=1)
    if kind == "esm2":
        return emb[idx]
    raise ValueError(kind)


def run(n_train: int = 8000, seed: int = 0) -> dict:
    from sklearn.linear_model import Ridge

    land = GB1Landscape()
    from src.data.esm_embeddings import load_pca_embeddings
    emb = load_pca_embeddings()

    # Restrict to variants that have an ESM embedding (the viable set at the
    # ablation threshold), so every representation sees the same variants.
    pool = np.flatnonzero(land.viable_nodes(0.1))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(pool.size)
    train_idx = pool[perm[:n_train]]
    test_idx = pool[perm[n_train:]]

    y = np.log10(np.maximum(land.f_safe(np.arange(C.N_VARIANTS)), 1e-4))
    y_tr, y_te = y[train_idx], y[test_idx]
    f_te = land.f_safe(test_idx)

    out = {"n_train": int(train_idx.size), "n_test": int(test_idx.size),
           "target": "log10 fitness", "models": {}}
    for kind in ("onehot", "onehot+pair", "esm2"):
        X_tr = features(kind, train_idx, emb)
        X_te = features(kind, test_idx, emb)
        model = Ridge(alpha=1.0).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        out["models"][kind] = {
            "n_features": int(X_tr.shape[1]),
            "spearman": float(spearmanr(f_te, pred).statistic),
            "mse": float(np.mean((pred - y_te) ** 2)),
            "ndcg_100": ndcg(f_te, pred, 100),
            "top10pct_recall": top_k_recall(f_te, pred, 0.1),
        }
    return out


def main():
    res = run()
    with open(C.RESULTS_DIR / "representation_probe.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"predicting log10 fitness, {res['n_train']:,} train / {res['n_test']:,} test\n")
    print(f"{'representation':<14} {'dims':>6} {'Spearman':>9} {'MSE':>8} "
          f"{'NDCG@100':>9} {'top-10% recall':>15}")
    for k, v in res["models"].items():
        print(f"{k:<14} {v['n_features']:>6} {v['spearman']:>9.3f} {v['mse']:>8.3f} "
              f"{v['ndcg_100']:>9.3f} {v['top10pct_recall']:>15.3f}")
    print(f"\nwrote {C.RESULTS_DIR / 'representation_probe.json'}")


if __name__ == "__main__":
    main()
