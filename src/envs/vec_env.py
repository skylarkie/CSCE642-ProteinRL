"""Vectorised copy of `MutationEnv` for RL training.

Semantics are identical to `src.envs.mutation_env.MutationEnv` with no
probing; `tests/test_env_equivalence.py` checks the two agree step for step on
random action sequences.  The vectorised version exists only for speed: PPO
needs on the order of a million transitions and a Python-loop environment
makes that the bottleneck.

Training query accounting uses a persistent `seen` bitmap over all 160,000
variants, so `n_unique_queries` is the exact number of distinct variants the
agent ever had measured during training.
"""
from __future__ import annotations

import numpy as np

from src import config as C
from src.envs.landscape import GB1Landscape, decode
from src.envs.mutation_env import STOP_ACTION

LOG_FLOOR = 1e-4


def _log(f):
    return np.log10(np.maximum(f, LOG_FLOOR))


class VecMutationEnv:
    def __init__(self, land: GB1Landscape, starts: np.ndarray, n_envs: int,
                 threshold: float, horizon: int = 8, reward: str = "dense",
                 fail_penalty: float = 1.0, seed: int = 0,
                 embeddings: np.ndarray | None = None):
        self.land = land
        self.starts = np.asarray(starts, dtype=np.int64)
        self.n = int(n_envs)
        self.threshold = float(threshold)
        self.horizon = int(horizon)
        self.reward_kind = reward
        self.fail_penalty = float(fail_penalty)
        self.rng = np.random.default_rng(seed)

        self.f_safe = land.f_safe(np.arange(C.N_VARIANTS)).astype(np.float64)
        self.nbrs = land.neighbours
        # State representation: one-hot over the four sites by default, or a
        # precomputed per-variant embedding (frozen ESM-2) when supplied.
        self.embeddings = embeddings
        self.repr_dim = C.N_SITES * C.N_AA if embeddings is None else embeddings.shape[1]
        self.obs_dim = self.repr_dim + 3
        self.n_actions = C.N_ACTIONS

        self.seen = np.zeros(C.N_VARIANTS, dtype=bool)
        self.n_unique_queries = 0
        self.n_total_steps = 0

        self.cur = np.empty(self.n, dtype=np.int64)
        self.t = np.zeros(self.n, dtype=np.int64)
        self.cur_f = np.empty(self.n)
        self.start_f = np.empty(self.n)
        self.best_f = np.empty(self.n)
        self._reset_idx(np.arange(self.n))

    # ---------------------------------------------------------------- query
    def _charge(self, idx: np.ndarray):
        idx = np.asarray(idx, dtype=np.int64)
        new = idx[~self.seen[idx]]
        if new.size:
            u = np.unique(new)
            self.seen[u] = True
            self.n_unique_queries += int(u.size)

    # ---------------------------------------------------------------- reset
    def _reset_idx(self, idx: np.ndarray):
        if idx.size == 0:
            return
        pick = self.starts[self.rng.integers(0, self.starts.size, size=idx.size)]
        self.cur[idx] = pick
        self.t[idx] = 0
        f = self.f_safe[pick]
        self.cur_f[idx] = f
        self.start_f[idx] = f
        self.best_f[idx] = f
        self._charge(pick)

    def reset(self):
        self._reset_idx(np.arange(self.n))
        return self.observe()

    # ------------------------------------------------------------------ obs
    def observe(self) -> np.ndarray:
        obs = np.zeros((self.n, self.obs_dim), dtype=np.float32)
        if self.embeddings is None:
            digits = decode(self.cur)
            rows = np.arange(self.n)[:, None]
            cols = np.arange(C.N_SITES)[None, :] * C.N_AA + digits
            obs[rows, cols] = 1.0
        else:
            obs[:, :self.repr_dim] = self.embeddings[self.cur]
        base = self.repr_dim
        obs[:, base + 0] = (self.horizon - self.t) / self.horizon
        obs[:, base + 1] = _log(self.cur_f) / 4.0
        obs[:, base + 2] = _log(self.best_f) / 4.0
        return obs

    # ----------------------------------------------------------------- step
    def step(self, actions: np.ndarray):
        """Returns obs, reward, done, info.  Finished lineages auto-reset, and
        `info['final_*']` carries the statistics of the episode that ended."""
        actions = np.asarray(actions, dtype=np.int64)
        self.n_total_steps += self.n
        n = self.n
        reward = np.zeros(n)
        stop = actions == STOP_ACTION
        move = ~stop

        nxt = self.cur.copy()
        f_next = self.cur_f.copy()
        if move.any():
            cand = self.nbrs[self.cur[move], actions[move]].astype(np.int64)
            self._charge(cand)
            nxt[move] = cand
            f_next[move] = self.f_safe[cand]

        viable = np.ones(n, dtype=bool)
        viable[move] = f_next[move] >= self.threshold

        failed = move & ~viable
        advanced = move & viable

        if self.reward_kind == "dense":
            reward[advanced] = _log(f_next[advanced]) - _log(self.cur_f[advanced])
        reward[failed] = -self.fail_penalty

        self.cur[advanced] = nxt[advanced]
        self.cur_f[advanced] = f_next[advanced]
        self.best_f[advanced] = np.maximum(self.best_f[advanced], f_next[advanced])
        self.t[advanced] += 1

        truncated = advanced & (self.t >= self.horizon)
        done = stop | failed | truncated

        # Terminal credit for the terminal-reward variant, and for STOP.
        ends = stop | truncated
        if self.reward_kind == "terminal" and ends.any():
            reward[ends] += _log(self.cur_f[ends]) - _log(self.start_f[ends])

        info = {
            "final_best": self.best_f[done].copy(),
            "final_start": self.start_f[done].copy(),
            "final_cur": self.cur_f[done].copy(),
            "final_failed": failed[done].copy(),
            "final_stopped": stop[done].copy(),
            "final_steps": self.t[done].copy(),
            "n_done": int(done.sum()),
        }
        self._reset_idx(np.flatnonzero(done))
        return self.observe(), reward, done, info
