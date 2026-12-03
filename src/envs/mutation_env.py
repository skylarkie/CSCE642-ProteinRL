"""Gymnasium-style viability-constrained mutation-planning environment.

Interface shared by every method in this project
------------------------------------------------
An episode starts at a viable variant `s0` and lasts at most `horizon`
substitutions.  At each step the agent may

  * **probe** any set of neighbouring variants -- `env.probe(actions)` returns
    their fitness, charges one oracle query per *uncached* variant, and
    carries no risk; and then
  * **commit** to one substitution, or STOP -- `env.step(action)`.

Committing to a variant that is unmeasured or has fitness below `threshold`
ends the episode as a **failure**: the lineage dies.  This is what makes the
problem sequential -- a commit is irreversible within the episode and the set
of variants still reachable depends on the path taken.

`step` follows the Gymnasium five-tuple convention so the environment can be
driven by a standard RL loop.  `probe` is an extra method; a pure RL policy
never calls it (and therefore spends `<= horizon` queries per episode), while
the screening baselines rely on it.

Query accounting
----------------
`QueryCounter` is shared across every environment instance in a run, so a
variant measured by one episode is free for the next.  It separates `probes`
from `commits` and tracks the number of *unique* variants ever measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src import config as C
from src.envs.landscape import GB1Landscape

STOP_ACTION = C.N_SUBSTITUTIONS  # action index 76


class QueryCounter:
    """Oracle budget with a cache shared by every method inside one run."""

    def __init__(self, budget: float = np.inf):
        self.budget = budget
        self.cache: dict[int, float] = {}
        self.n_probe_queries = 0
        self.n_commit_queries = 0

    # -- accounting -------------------------------------------------------
    @property
    def n_queries(self) -> int:
        return self.n_probe_queries + self.n_commit_queries

    @property
    def n_unique(self) -> int:
        return len(self.cache)

    @property
    def exhausted(self) -> bool:
        return self.n_queries >= self.budget

    def measure(self, landscape: GB1Landscape, indices, kind: str) -> np.ndarray:
        """Return fitness for `indices`, charging one query per uncached one."""
        indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        out = np.empty(indices.shape, dtype=np.float64)
        n_new = 0
        for i, idx in enumerate(indices):
            key = int(idx)
            if key in self.cache:
                out[i] = self.cache[key]
            else:
                val = float(landscape.f_safe(key))  # -inf when unmeasured
                self.cache[key] = val
                out[i] = val
                n_new += 1
        if kind == "probe":
            self.n_probe_queries += n_new
        else:
            self.n_commit_queries += n_new
        return out

    def reset_counts(self):
        self.n_probe_queries = 0
        self.n_commit_queries = 0


@dataclass
class EpisodeRecord:
    start: int
    path: list = field(default_factory=list)
    fitness: list = field(default_factory=list)
    failed: bool = False
    stopped: bool = False
    n_probe_queries: int = 0
    n_commit_queries: int = 0

    @property
    def best_viable_fitness(self) -> float:
        return max(self.fitness) if self.fitness else -np.inf

    @property
    def n_steps(self) -> int:
        return len(self.path) - 1

    @property
    def had_decrease(self) -> bool:
        """True if the trajectory ever accepted a strictly worse variant."""
        f = self.fitness
        return any(f[i + 1] < f[i] - 1e-12 for i in range(len(f) - 1))

    @property
    def had_reversion(self) -> bool:
        """True if any site was changed and later changed back."""
        from src.envs.landscape import decode
        d = decode(np.asarray(self.path))
        for site in range(C.N_SITES):
            seen = d[:, site]
            for i in range(len(seen)):
                for j in range(i + 2, len(seen)):
                    if seen[j] == seen[i] and any(seen[k] != seen[i] for k in range(i + 1, j)):
                        return True
        return False


class MutationEnv:
    """One lineage.  Construct once per run and `reset(start)` per episode."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        landscape: GB1Landscape,
        counter: QueryCounter,
        threshold: float,
        horizon: int = 8,
        reward: str = "dense",
        fail_penalty: float = 1.0,
        rng: np.random.Generator | None = None,
        embeddings: np.ndarray | None = None,
    ):
        self.land = landscape
        self.counter = counter
        self.threshold = float(threshold)
        self.horizon = int(horizon)
        assert reward in ("dense", "terminal")
        self.reward_kind = reward
        self.fail_penalty = float(fail_penalty)
        self.rng = rng or np.random.default_rng()

        self.n_actions = C.N_ACTIONS
        self.embeddings = embeddings
        self.repr_dim = C.N_SITES * C.N_AA if embeddings is None else embeddings.shape[1]
        self.obs_dim = self.repr_dim + 3

    # ------------------------------------------------------------------ obs
    def _observe(self) -> np.ndarray:
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        if self.embeddings is None:
            digits = np.asarray(self.cur_digits)
            obs[np.arange(C.N_SITES) * C.N_AA + digits] = 1.0
        else:
            obs[:self.repr_dim] = self.embeddings[self.cur]
        base = self.repr_dim
        obs[base + 0] = (self.horizon - self.t) / self.horizon
        # Fitness spans [0, 8.76] with a heavy left tail; compress with log.
        obs[base + 1] = np.log10(max(self.cur_fitness, 1e-4)) / 4.0
        obs[base + 2] = np.log10(max(self.best_fitness, 1e-4)) / 4.0
        return obs

    # ---------------------------------------------------------------- reset
    def reset(self, start: int, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.start = int(start)
        self.cur = int(start)
        self.t = 0
        f0 = float(self.counter.measure(self.land, self.cur, "commit")[0])
        if not np.isfinite(f0) or f0 < self.threshold:
            raise ValueError(f"start variant {self.land.variant(start)} is not viable at tau={self.threshold}")
        self.cur_fitness = f0
        self.best_fitness = f0
        self.record = EpisodeRecord(start=self.start, path=[self.cur], fitness=[f0])
        self._q0 = (self.counter.n_probe_queries, self.counter.n_commit_queries)
        return self._observe(), {"action_mask": self.legal_action_mask()}

    @property
    def cur_digits(self):
        from src.envs.landscape import decode
        return decode(np.array([self.cur]))[0]

    # ---------------------------------------------------------------- masks
    def legal_action_mask(self) -> np.ndarray:
        """Actions the agent is *allowed* to take.  This encodes no fitness
        information: every substitution is legal plus STOP.  (The viability of
        a move is exactly what the agent has to figure out.)"""
        return np.ones(self.n_actions, dtype=bool)

    def viability_mask(self) -> np.ndarray:
        """Ground-truth viability of each substitution.  Used ONLY by the
        `oracle_masked` ablation and by the exact analysis -- never by a method
        in the main comparison, because computing it would cost 76 queries."""
        m = np.zeros(self.n_actions, dtype=bool)
        m[:C.N_SUBSTITUTIONS] = self.land.action_mask(self.cur, self.threshold)
        m[STOP_ACTION] = True
        return m

    # ---------------------------------------------------------------- probe
    def probe(self, actions) -> np.ndarray:
        """Measure neighbours without committing.  Returns fitness (-inf for
        unmeasured variants).  Charges one query per uncached variant."""
        actions = np.atleast_1d(np.asarray(actions, dtype=np.int64))
        idx = self.land.neighbours[self.cur][actions].astype(np.int64)
        return self.counter.measure(self.land, idx, "probe")

    def probe_from(self, index: int, actions) -> np.ndarray:
        """Probe neighbours of an arbitrary variant, not just the current one.

        Needed by search methods that explore a candidate lineage *in
        simulation* before committing to it.  Charged identically."""
        actions = np.atleast_1d(np.asarray(actions, dtype=np.int64))
        idx = self.land.neighbours[int(index)][actions].astype(np.int64)
        return self.counter.measure(self.land, idx, "probe")

    def neighbour_index(self, action: int) -> int:
        return int(self.land.neighbours[self.cur][action])

    # ----------------------------------------------------------------- step
    def step(self, action: int):
        """Commit to `action`.  Returns (obs, reward, terminated, truncated, info)."""
        action = int(action)
        info: dict = {}

        if action == STOP_ACTION:
            self.record.stopped = True
            reward = self._terminal_bonus()
            self._finish()
            return self._observe(), reward, True, False, {"reason": "stop", **self._info()}

        nxt = self.neighbour_index(action)
        f_next = float(self.counter.measure(self.land, nxt, "commit")[0])
        viable = np.isfinite(f_next) and f_next >= self.threshold

        if not viable:
            # The lineage dies.  Fitness of a dead lineage is not credited.
            self.record.failed = True
            reward = -self.fail_penalty
            if self.reward_kind == "dense":
                pass  # the penalty is the whole reward for a failed transition
            self._finish()
            info = {"reason": "unmeasured" if not np.isfinite(f_next) else "non_viable"}
            return self._observe(), reward, True, False, {**info, **self._info()}

        prev_f = self.cur_fitness
        self.cur = nxt
        self.cur_fitness = f_next
        self.best_fitness = max(self.best_fitness, f_next)
        self.t += 1
        self.record.path.append(nxt)
        self.record.fitness.append(f_next)

        terminated = False
        truncated = False
        reward = 0.0
        if self.reward_kind == "dense":
            reward = self._scale(f_next) - self._scale(prev_f)
        if self.t >= self.horizon:
            truncated = True
            reward += self._terminal_bonus()
            self._finish()
        return self._observe(), reward, terminated, truncated, self._info()

    # ------------------------------------------------------------- internals
    @staticmethod
    def _scale(f: float) -> float:
        """Reward scale.  Raw fitness is heavily skewed (median 0.003, max
        8.76); log fitness makes improvements comparable across the range and
        keeps returns O(1)."""
        return float(np.log10(max(f, 1e-4)))

    def _terminal_bonus(self) -> float:
        if self.reward_kind == "terminal":
            return self._scale(self.cur_fitness) - self._scale(self.record.fitness[0])
        return 0.0

    def _finish(self):
        self.record.n_probe_queries = self.counter.n_probe_queries - self._q0[0]
        self.record.n_commit_queries = self.counter.n_commit_queries - self._q0[1]

    def _info(self) -> dict:
        return {
            "fitness": self.cur_fitness,
            "best_fitness": self.best_fitness,
            "action_mask": self.legal_action_mask(),
            "record": self.record,
        }
