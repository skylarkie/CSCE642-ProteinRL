"""Build the GB1 four-site lookup landscape from experimental DMS measurements.

Primary source
    Wu, Dai, Olson, Lloyd-Smith, Sun (2016), "Adaptation in protein fitness
    landscapes is facilitated by indirect paths", eLife 5:e16965,
    Supplementary Dataset 1 (elife-16965-supp1-v4.xlsx).  Columns:
    Variants (4-letter string over sites V39/D40/G41/V54), HD, Count input,
    Count selected, Fitness.  Fitness is the enrichment ratio normalised so
    that the wild type VDGV has fitness 1.0.

Cross-check source
    ProteinGym v1.1 assay SPG1_STRSG_Wu_2016 (Notin et al., 2023).  We verify
    that the ProteinGym DMS_score column reproduces the eLife Fitness column,
    then keep the eLife values (they include the wild type, which ProteinGym's
    mutant-only file does not).

Output
    data/gb1_landscape.npz with
        fitness  float64[160000]  NaN where the variant was never measured
        measured bool[160000]
    Flat index of a variant (a0,a1,a2,a3) is  a0*8000 + a1*400 + a2*20 + a3
    with amino-acid indices taken from config.AMINO_ACIDS.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src import config as C  # noqa: E402

ELIFE_XLSX = C.RAW_DIR / "elife-16965-supp1-v4.xlsx"
PROTEINGYM_CSV = C.RAW_DIR / "pg_extract" / "SPG1_STRSG_Wu_2016.csv"


def variant_to_index(variant: str) -> int:
    """Flat index of a 4-letter variant string."""
    idx = 0
    for ch in variant:
        idx = idx * C.N_AA + C.AA_TO_IDX[ch]
    return idx


def index_to_variant(idx: int) -> str:
    out = []
    for _ in range(C.N_SITES):
        idx, r = divmod(idx, C.N_AA)
        out.append(C.AMINO_ACIDS[r])
    return "".join(reversed(out))


def _load_elife() -> pd.DataFrame:
    df = pd.read_excel(ELIFE_XLSX, sheet_name=0)
    df = df.rename(columns={"Variants": "variant", "Fitness": "fitness"})
    df["variant"] = df["variant"].astype(str).str.strip().str.upper()
    ok = df["variant"].str.fullmatch(f"[{C.AMINO_ACIDS}]{{{C.N_SITES}}}")
    if not ok.all():
        raise ValueError(f"{(~ok).sum()} malformed variant strings in eLife file")
    if df["variant"].duplicated().any():
        raise ValueError("duplicate variants in eLife file")
    return df


def _crosscheck_proteingym(elife: pd.DataFrame) -> dict:
    """Confirm ProteinGym's DMS_score reproduces the eLife fitness values."""
    if not PROTEINGYM_CSV.exists():
        return {"status": "skipped (ProteinGym file absent)"}
    pg = pd.read_csv(PROTEINGYM_CSV, usecols=["mutant", "DMS_score"])
    wt_by_pos = dict(zip(C.PROTEINGYM_SITES, C.WILD_TYPE))

    def mutant_to_variant(m: str) -> str:
        seq = list(C.WILD_TYPE)
        for sub in m.split(":"):
            pos, wt, mt = int(sub[1:-1]), sub[0], sub[-1]
            if wt_by_pos[pos] != wt:
                raise ValueError(f"wild-type mismatch in {sub}")
            seq[C.PROTEINGYM_SITES.index(pos)] = mt
        return "".join(seq)

    pg["variant"] = pg["mutant"].map(mutant_to_variant)
    merged = pg.merge(elife[["variant", "fitness"]], on="variant", how="inner")
    diff = (merged["DMS_score"] - merged["fitness"]).abs()
    return {
        "status": "ok",
        "n_matched": int(len(merged)),
        "n_proteingym": int(len(pg)),
        "max_abs_diff": float(diff.max()),
        "spearman": float(merged["DMS_score"].corr(merged["fitness"], method="spearman")),
    }


def build(verbose: bool = True) -> dict:
    elife = _load_elife()
    check = _crosscheck_proteingym(elife)

    fitness = np.full(C.N_VARIANTS, np.nan, dtype=np.float64)
    idx = elife["variant"].map(variant_to_index).to_numpy()
    fitness[idx] = elife["fitness"].to_numpy(dtype=np.float64)
    measured = ~np.isnan(fitness)

    wt_idx = variant_to_index(C.WILD_TYPE)
    if not measured[wt_idx]:
        raise ValueError("wild type missing from the landscape")
    wt_fit = float(fitness[wt_idx])
    if abs(wt_fit - 1.0) > 1e-9:
        raise ValueError(f"wild-type fitness is {wt_fit}, expected 1.0")

    np.savez_compressed(C.LANDSCAPE_NPZ, fitness=fitness, measured=measured)

    meta = {
        "n_total": int(C.N_VARIANTS),
        "n_measured": int(measured.sum()),
        "coverage": float(measured.mean()),
        "wt_variant": C.WILD_TYPE,
        "wt_fitness": wt_fit,
        "max_fitness": float(np.nanmax(fitness)),
        "argmax_variant": index_to_variant(int(np.nanargmax(fitness))),
        "median_fitness": float(np.nanmedian(fitness)),
        "frac_above_wt": float(np.nanmean(fitness[measured] > wt_fit)),
        "proteingym_crosscheck": check,
    }
    if verbose:
        for k, v in meta.items():
            print(f"{k:>24}: {v}")
        print(f"\nwrote {C.LANDSCAPE_NPZ}")
    return meta


def load_landscape():
    """Return (fitness, measured) arrays, building them if necessary."""
    if not C.LANDSCAPE_NPZ.exists():
        build(verbose=False)
    z = np.load(C.LANDSCAPE_NPZ)
    return z["fitness"], z["measured"]


if __name__ == "__main__":
    build()
