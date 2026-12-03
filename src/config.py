"""Central paths and constants for the GB1 viability-constrained mutation project.

Large or regenerable artefacts (raw downloads, pretrained model weights, caches)
live under GROUP_DIR on shared project storage; only code, compact processed
data, results tables and figures live in the repository.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent

# Shared project storage (overridable so the code runs on another machine).
GROUP_DIR = Path(
    os.environ.get(
        "GB1RL_GROUP_DIR",
        "/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642",
    )
)

RAW_DIR = GROUP_DIR / "data_raw"
MODEL_DIR = GROUP_DIR / "models"
CACHE_DIR = GROUP_DIR / "cache"

DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"
FIGURE_DIR = REPO_DIR / "figures"

for _d in (DATA_DIR, RESULTS_DIR, FIGURE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- landscape --
# The 20 canonical amino acids, in a fixed order used for all one-hot encodings
# and for the flat variant index.
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AMINO_ACIDS)}
N_AA = len(AMINO_ACIDS)

# Wu et al. (2016) mutate four sites of protein G domain B1.  Domain numbering
# V39, D40, G41, V54; the same sites appear as 265/266/267/280 in the
# full-length ProteinGym target sequence for SPG1_STRSG_Wu_2016.
SITES = (39, 40, 41, 54)
PROTEINGYM_SITES = (265, 266, 267, 280)
N_SITES = len(SITES)
WILD_TYPE = "VDGV"

N_VARIANTS = N_AA ** N_SITES  # 160,000
N_SUBSTITUTIONS = N_SITES * (N_AA - 1)  # 76
N_ACTIONS = N_SUBSTITUTIONS + 1  # + STOP

LANDSCAPE_NPZ = DATA_DIR / "gb1_landscape.npz"


def cpu_budget(default: int = 8) -> int:
    """Number of CPUs we may actually use.

    `os.cpu_count()` reports the machine's cores, which on a shared cluster
    node is wildly more than a session is allowed: our login node reports 96
    cores but the cgroup grants 8.  Oversubscribing against that quota makes
    every worker slower without finishing any sooner, so default worker counts
    are taken from the quota when one exists.
    """
    for path in (
        "/sys/fs/cgroup/cpu.max",                                   # cgroup v2, own slice
        f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/cpu.max",
    ):
        try:
            quota, period = open(path).read().split()
            if quota != "max":
                return max(1, int(int(quota) // int(period)))
        except (OSError, ValueError):
            pass
    try:  # cgroup v1
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or default
