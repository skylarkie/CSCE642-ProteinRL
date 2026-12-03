"""PPO (Schulman et al., 2017) for viability-constrained mutation planning.

Standard clipped-surrogate PPO with GAE(lambda), a shared-trunk
actor-critic MLP, and no action masking: the whole point of the lineage regime
is that the agent must *learn* which substitutions stay viable rather than
being told.  (The masked variant is available as an ablation.)

The policy is trained on the training split of start states and evaluated on
held-out starts, so what is measured is generalisation across the task
distribution, not memorisation of one search instance.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import config as C
from src.envs.landscape import GB1Landscape
from src.envs.vec_env import VecMutationEnv


@dataclass
class PPOConfig:
    total_steps: int = 600_000
    n_envs: int = 64
    rollout_len: int = 32
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    gamma: float = 1.0          # finite horizon, no discounting needed
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden: int = 256
    threshold: float = 0.1
    horizon: int = 8
    reward: str = "dense"
    fail_penalty: float = 1.0
    seed: int = 0
    anneal_lr: bool = True
    mask_actions: bool = False   # ablation only


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        # Orthogonal init with a small policy-head gain: standard PPO practice,
        # keeps the initial policy close to uniform over 77 actions.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.orthogonal_(self.v.weight, 1.0)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.pi(h), self.v(h).squeeze(-1)


def train_ppo(cfg: PPOConfig, land: GB1Landscape, train_starts: np.ndarray,
              log_every: int = 20, verbose: bool = True,
              embeddings: np.ndarray | None = None):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cpu")  # 83-dim MLP: CPU is faster than GPU here

    env = VecMutationEnv(land, train_starts, cfg.n_envs, cfg.threshold, cfg.horizon,
                         cfg.reward, cfg.fail_penalty, seed=cfg.seed,
                         embeddings=embeddings)
    net = ActorCritic(env.obs_dim, env.n_actions, cfg.hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

    n_updates = max(1, cfg.total_steps // (cfg.n_envs * cfg.rollout_len))
    obs = torch.as_tensor(env.reset(), dtype=torch.float32)

    history = []
    ep_best, ep_fail, ep_ret = [], [], []
    t0 = time.time()

    for update in range(n_updates):
        if cfg.anneal_lr:
            for g in opt.param_groups:
                g["lr"] = cfg.lr * (1.0 - update / n_updates)

        buf_obs = torch.zeros(cfg.rollout_len, cfg.n_envs, env.obs_dim)
        buf_act = torch.zeros(cfg.rollout_len, cfg.n_envs, dtype=torch.long)
        buf_logp = torch.zeros(cfg.rollout_len, cfg.n_envs)
        buf_rew = torch.zeros(cfg.rollout_len, cfg.n_envs)
        buf_done = torch.zeros(cfg.rollout_len, cfg.n_envs)
        buf_val = torch.zeros(cfg.rollout_len, cfg.n_envs)

        for step in range(cfg.rollout_len):
            with torch.no_grad():
                logits, value = net(obs)
                if cfg.mask_actions:
                    logits = logits.masked_fill(~_mask_tensor(env), -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                action = dist.sample()
                logp = dist.log_prob(action)
            buf_obs[step] = obs
            buf_act[step] = action
            buf_logp[step] = logp
            buf_val[step] = value

            nobs, rew, done, info = env.step(action.numpy())
            buf_rew[step] = torch.as_tensor(rew, dtype=torch.float32)
            buf_done[step] = torch.as_tensor(done.astype(np.float32))
            obs = torch.as_tensor(nobs, dtype=torch.float32)

            if info["n_done"]:
                ep_best.append(info["final_best"])
                ep_fail.append(info["final_failed"])

        with torch.no_grad():
            _, last_value = net(obs)

        # GAE.  Episodes always terminate (horizon, STOP, or death) and the
        # terminal value is zero, so `done` bootstrapping is exact.
        adv = torch.zeros_like(buf_rew)
        lastgaelam = torch.zeros(cfg.n_envs)
        for t in reversed(range(cfg.rollout_len)):
            nextnonterminal = 1.0 - buf_done[t]
            nextvalue = last_value if t == cfg.rollout_len - 1 else buf_val[t + 1]
            delta = buf_rew[t] + cfg.gamma * nextvalue * nextnonterminal - buf_val[t]
            lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        ret = adv + buf_val

        b_obs = buf_obs.reshape(-1, env.obs_dim)
        b_act = buf_act.reshape(-1)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)

        n = b_obs.shape[0]
        mb = n // cfg.minibatches
        idx = np.arange(n)
        for _ in range(cfg.epochs):
            np.random.shuffle(idx)
            for s in range(0, n, mb):
                j = torch.as_tensor(idx[s:s + mb])
                logits, value = net(b_obs[j])
                dist = torch.distributions.Categorical(logits=logits)
                newlogp = dist.log_prob(b_act[j])
                ratio = (newlogp - b_logp[j]).exp()
                a = b_adv[j]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                vloss = F.mse_loss(value, b_ret[j])
                ent = dist.entropy().mean()
                loss = pg + cfg.value_coef * vloss - cfg.entropy_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()

        if (update + 1) % log_every == 0 or update == n_updates - 1:
            best = np.concatenate(ep_best[-50:]) if ep_best else np.array([np.nan])
            fail = np.concatenate(ep_fail[-50:]) if ep_fail else np.array([np.nan])
            rec = {
                "update": update + 1,
                "env_steps": int(env.n_total_steps),
                "unique_queries": int(env.n_unique_queries),
                "mean_best_fitness": float(np.nanmean(best)),
                "fail_rate": float(np.nanmean(fail)),
                "entropy": float(ent.item()),
                "seconds": time.time() - t0,
            }
            history.append(rec)
            if verbose:
                print(f"  upd {rec['update']:>4}/{n_updates}  steps {rec['env_steps']:>8,}  "
                      f"uniq_q {rec['unique_queries']:>7,}  best_f {rec['mean_best_fitness']:>6.3f}  "
                      f"fail {rec['fail_rate']:.3f}  H {rec['entropy']:.2f}  "
                      f"{rec['seconds']:.0f}s", flush=True)

    stats = {
        "config": asdict(cfg),
        "train_env_steps": int(env.n_total_steps),
        "train_unique_queries": int(env.n_unique_queries),
        "wall_seconds": time.time() - t0,
        "history": history,
    }
    return net, stats


def _mask_tensor(env: VecMutationEnv) -> torch.Tensor:
    m = np.zeros((env.n, env.n_actions), dtype=bool)
    nb = env.nbrs[env.cur].astype(np.int64)
    m[:, :C.N_SUBSTITUTIONS] = env.f_safe[nb] >= env.threshold
    m[:, C.N_SUBSTITUTIONS] = True
    return torch.as_tensor(m)


# ----------------------------------------------------------- policy wrappers
class PPOPolicy:
    """Deployment-time wrapper matching the baseline call signature.

    `probe_k = 0` is the pure policy: it commits to the action it samples and
    therefore spends at most `horizon` oracle queries per episode.
    `probe_k > 0` is the hybrid: probe the policy's top-k actions, then commit
    to the best viable one -- the policy acts as a learned prior over which
    substitutions are worth screening.
    """

    def __init__(self, net: ActorCritic, probe_k: int = 0, greedy: bool = True,
                 use_oracle_mask: bool = False):
        self.net = net
        self.probe_k = int(probe_k)
        self.greedy = greedy
        # Only for the `masked` ablation, which must deploy under the same
        # information it trained with.  This is an upper bound, not a method:
        # obtaining the mask honestly would cost 76 queries per state.
        self.use_oracle_mask = bool(use_oracle_mask)

    def __call__(self, env, start: int, budget: int, rng: np.random.Generator):
        from src.baselines.search import RunResult, _budget_left

        env.reset(start)
        before = (env.counter.n_probe_queries, env.counter.n_commit_queries)
        best_f, best_idx = env.cur_fitness, env.cur
        obs = env._observe()

        for _ in range(env.horizon):
            if _budget_left(env, before, budget) <= 0:
                break
            with torch.no_grad():
                logits, _ = self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                logits = logits.squeeze(0)
            if self.use_oracle_mask:
                mask = torch.as_tensor(env.viability_mask())
                logits = logits.masked_fill(~mask, -1e9)

            if self.probe_k > 0:
                left = _budget_left(env, before, budget)
                k = int(min(self.probe_k, C.N_SUBSTITUTIONS, max(1, left - 1)))
                order = torch.argsort(logits[:C.N_SUBSTITUTIONS], descending=True).numpy()[:k]
                vals = env.probe(order)
                ok = vals >= env.threshold
                if not ok.any():
                    break
                a = int(order[int(np.argmax(np.where(ok, vals, -np.inf)))])
            elif self.greedy:
                a = int(torch.argmax(logits).item())
            else:
                p = torch.softmax(logits, dim=-1).numpy()
                a = int(rng.choice(len(p), p=p))

            obs, _, term, trunc, _ = env.step(a)
            if not env.record.failed and env.cur_fitness > best_f:
                best_f, best_idx = env.cur_fitness, env.cur
            if term or trunc:
                break

        rec = env.record
        n_probe = env.counter.n_probe_queries - before[0]
        n_commit = env.counter.n_commit_queries - before[1]
        return RunResult(
            start=env.start, best_fitness=float(best_f),
            final_fitness=float(rec.fitness[-1]),
            n_queries=n_probe + n_commit, n_probe=n_probe, n_commit=n_commit,
            failed=rec.failed, n_steps=rec.n_steps,
            had_decrease=rec.had_decrease, had_reversion=rec.had_reversion,
            best_variant_index=int(best_idx),
        )


def save(net: ActorCritic, stats: dict, path):
    torch.save({"state_dict": net.state_dict(), "stats": stats}, path)


def load(path, obs_dim: int, n_actions: int, hidden: int = 256):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = ActorCritic(obs_dim, n_actions, hidden)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net, blob["stats"]
