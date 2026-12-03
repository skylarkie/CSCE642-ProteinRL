"""Frozen ESM-2 representations of GB1 variants (stretch goal).

We embed the 56-residue protein G B1 domain in its native context, taken
directly from the ProteinGym target sequence for SPG1_STRSG_Wu_2016 (residues
227-282 of the full-length protein).  Within that window the four mutable
sites fall at 1-indexed positions 39, 40, 41 and 54 -- the canonical GB1
numbering -- which we assert at load time.

Representation.  Mean-pooling over 56 residues would barely move when only 4
of them change, so we take the per-residue hidden states *at the four mutable
positions* and concatenate them (4 x d).  The result is reduced to
`n_components` dimensions by a PCA fitted on the training-split variants only,
which keeps the RL input small and keeps test variants out of the fit.

Weights and the embedding cache are written under the shared group directory,
never into the repository.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from src import config as C

# Residues 227-282 of the SPG1_STRSG full-length target, wild type restored.
GB1_DOMAIN = "DQYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
DOMAIN_SITES = (39, 40, 41, 54)  # 1-indexed within GB1_DOMAIN
ESM_MODEL = "facebook/esm2_t12_35M_UR50D"

EMB_RAW = C.CACHE_DIR / "esm2_t12_sites.f16.npy"
EMB_PCA = C.DATA_DIR / "esm2_pca.npz"


def _check_domain():
    for p, aa in zip(DOMAIN_SITES, C.WILD_TYPE):
        assert GB1_DOMAIN[p - 1] == aa, f"site {p} is {GB1_DOMAIN[p-1]}, expected {aa}"
    assert len(GB1_DOMAIN) == 56


def variant_sequences(indices: np.ndarray) -> list[str]:
    from src.envs.landscape import decode
    digits = decode(indices)
    base = list(GB1_DOMAIN)
    out = []
    for row in digits:
        s = list(base)
        for p, a in zip(DOMAIN_SITES, row):
            s[p - 1] = C.AMINO_ACIDS[a]
        out.append("".join(s))
    return out


def build_raw(batch_size: int = 512, min_fitness: float = 0.1, verbose: bool = True):
    """Embed every variant once and memmap the site-level hidden states."""
    _check_domain()
    os.environ.setdefault("HF_HOME", str(C.CACHE_DIR / "hf"))
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("ESM_THREADS", min(32, os.cpu_count() or 8))))
    tok = AutoTokenizer.from_pretrained(ESM_MODEL, cache_dir=str(C.MODEL_DIR / "hf"))
    model = AutoModel.from_pretrained(ESM_MODEL, cache_dir=str(C.MODEL_DIR / "hf")).eval()
    d = model.config.hidden_size

    # A policy only ever *occupies* a viable variant -- committing to anything
    # else ends the episode -- so we need embeddings only for the viable set at
    # the threshold the representation ablation runs at (tau = 0.1), which also
    # contains the whole start pool.  Everything else stays zero.  Embedding the
    # tau = 0.01 set instead would triple the cost for states no ablation visits.
    from src.envs.landscape import GB1Landscape
    land = GB1Landscape()
    todo = np.flatnonzero(land.viable_nodes(min_fitness))
    if verbose:
        print(f"embedding {todo.size:,} variants (viable at tau >= {min_fitness}) "
              f"with {ESM_MODEL}", flush=True)

    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(
        EMB_RAW, mode="w+", dtype=np.float16,
        shape=(C.N_VARIANTS, len(DOMAIN_SITES) * d))

    # ESM tokenisation prepends <cls>, so residue i is at token index i.
    site_tokens = [p for p in DOMAIN_SITES]

    with torch.no_grad():
        for s in range(0, todo.size, batch_size):
            idx = todo[s:s + batch_size]
            seqs = variant_sequences(idx)
            enc = tok(seqs, return_tensors="pt", padding=True)
            h = model(**enc).last_hidden_state           # (B, L, d)
            feats = h[:, site_tokens, :].reshape(len(idx), -1)
            out[idx] = feats.numpy().astype(np.float16)
            if verbose and (s // batch_size) % 5 == 0:
                print(f"  {s + len(idx):>7,}/{todo.size:,}", flush=True)
    out.flush()
    if verbose:
        print(f"wrote {EMB_RAW}  shape {out.shape}  ({EMB_RAW.stat().st_size/1e6:.0f} MB)")
    return EMB_RAW


def build_pca(n_components: int = 128, verbose: bool = True):
    """Fit PCA on TRAIN-split variants only, then project every variant."""
    from sklearn.decomposition import PCA

    from src.envs.tasks import TaskSet
    from src.envs.landscape import GB1Landscape

    raw = np.load(EMB_RAW, mmap_mode="r")
    tasks = TaskSet()
    land = GB1Landscape()

    # Fit on the training starts and everything viable within reach of them at
    # the loosest threshold, so the basis covers the states a policy occupies.
    viable = np.flatnonzero(land.viable_nodes(0.1))
    rng = np.random.default_rng(0)
    fit_idx = np.unique(np.concatenate([
        tasks.train,
        rng.choice(viable, size=min(20000, viable.size), replace=False),
    ]))
    # Exclude anything in the test split from the fit.
    test_set = set(tasks.test.tolist())
    fit_idx = np.array([i for i in fit_idx if int(i) not in test_set], dtype=np.int64)

    X = np.asarray(raw[fit_idx], dtype=np.float32)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    pca = PCA(n_components=n_components, random_state=0).fit((X - mu) / sd)

    proj = np.empty((C.N_VARIANTS, n_components), dtype=np.float32)
    for s in range(0, C.N_VARIANTS, 20000):
        blk = np.asarray(raw[s:s + 20000], dtype=np.float32)
        proj[s:s + 20000] = pca.transform((blk - mu) / sd)
    scale = proj[fit_idx].std(axis=0) + 1e-6
    proj /= scale  # unit variance per component, so the MLP sees O(1) inputs

    np.savez_compressed(EMB_PCA, proj=proj.astype(np.float32),
                        explained=pca.explained_variance_ratio_,
                        n_fit=len(fit_idx))
    if verbose:
        print(f"PCA {n_components} comps, fitted on {len(fit_idx):,} variants, "
              f"explains {pca.explained_variance_ratio_.sum():.3f} of variance")
        print(f"wrote {EMB_PCA}")
    return EMB_PCA


def load_pca_embeddings() -> np.ndarray:
    return np.load(EMB_PCA)["proj"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--components", type=int, default=128)
    ap.add_argument("--min-fitness", type=float, default=0.1)
    ap.add_argument("--skip-raw", action="store_true")
    a = ap.parse_args()
    if not a.skip_raw:
        build_raw(batch_size=a.batch_size, min_fitness=a.min_fitness)
    build_pca(n_components=a.components)
