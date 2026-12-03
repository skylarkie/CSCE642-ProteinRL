"""Combinatorial structure of the GB1 four-site landscape.

The landscape is a graph on 20^4 = 160,000 nodes.  Two variants are adjacent
when they differ at exactly one of the four sites, so every node has
4 x 19 = 76 neighbours.  `neighbour_table()` materialises that adjacency once
(160,000 x 76 int32 = 46 MB) so every agent and baseline shares exactly the
same move set.
"""
from __future__ import annotations

import functools

import numpy as np

from src import config as C
from src.data.prepare_gb1 import index_to_variant, load_landscape, variant_to_index

STRIDES = np.array([C.N_AA ** (C.N_SITES - 1 - i) for i in range(C.N_SITES)], dtype=np.int64)


def decode(indices: np.ndarray) -> np.ndarray:
    """Flat indices -> (n, 4) array of amino-acid indices."""
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 1)
    return (indices // STRIDES) % C.N_AA


def encode(digits: np.ndarray) -> np.ndarray:
    """(n, 4) amino-acid indices -> flat indices."""
    return (np.asarray(digits, dtype=np.int64) * STRIDES).sum(axis=-1)


@functools.lru_cache(maxsize=1)
def neighbour_table() -> np.ndarray:
    """(160000, 76) int32: neighbour_table()[i, a] is the variant reached from
    variant i by action a.  Action a = 19 * site + k selects the k-th amino acid
    other than the one currently at `site`, in the fixed order of
    config.AMINO_ACIDS.  The ordering is a deterministic function of the current
    residue only, so it never leaks fitness information.
    """
    all_idx = np.arange(C.N_VARIANTS, dtype=np.int64)
    digits = decode(all_idx)
    table = np.empty((C.N_VARIANTS, C.N_SUBSTITUTIONS), dtype=np.int32)
    for site in range(C.N_SITES):
        cur = digits[:, site]
        # alternatives[i] = sorted list of the 19 amino acids != cur[i]
        alts = np.tile(np.arange(C.N_AA, dtype=np.int64), (C.N_VARIANTS, 1))
        keep = alts != cur[:, None]
        alts = alts[keep].reshape(C.N_VARIANTS, C.N_AA - 1)
        base = all_idx - cur * STRIDES[site]
        cols = slice(site * (C.N_AA - 1), (site + 1) * (C.N_AA - 1))
        table[:, cols] = (base[:, None] + alts * STRIDES[site]).astype(np.int32)
    return table


class GB1Landscape:
    """Experimental lookup oracle with explicit query accounting.

    `fitness` is the Wu et al. (2016) enrichment ratio (wild type = 1.0);
    unmeasured variants are NaN.  Unmeasured variants are *excluded from the
    action set* for every method rather than being imputed, so no method is
    ever charged for, or rewarded by, a fitness value that does not exist.
    """

    def __init__(self):
        self.fitness, self.measured = load_landscape()
        self.neighbours = neighbour_table()
        self.wt_index = variant_to_index(C.WILD_TYPE)
        self.wt_fitness = float(self.fitness[self.wt_index])
        self.best_fitness = float(np.nanmax(self.fitness))
        self.best_index = int(np.nanargmax(self.fitness))
        # Fitness with NaN replaced by -inf: safe for argmax/comparison.
        self._f_safe = np.where(self.measured, self.fitness, -np.inf)

    # ------------------------------------------------------------------ util
    def f(self, index) -> np.ndarray | float:
        return self.fitness[index]

    def f_safe(self, index) -> np.ndarray | float:
        return self._f_safe[index]

    def variant(self, index: int) -> str:
        return index_to_variant(int(index))

    def index(self, variant: str) -> int:
        return variant_to_index(variant)

    def action_mask(self, index: int, threshold: float) -> np.ndarray:
        """Boolean mask over the 76 substitutions: True where the neighbour was
        measured and is viable at `threshold`."""
        nb = self.neighbours[index]
        return self._f_safe[nb] >= threshold

    def viable_nodes(self, threshold: float) -> np.ndarray:
        return self._f_safe >= threshold
