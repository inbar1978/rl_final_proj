"""
Actor-Critic agent trained with PPO (clipped policy-gradient), with action masking.

Course link: lecture 9 (policy gradients, actor-critic, advantage = TD error / GAE).
Why a stochastic policy here: Hanamikoji has hidden information, so a policy
that is predictable can be exploited; policy-gradient methods can learn mixed
(randomised) strategies, while greedy value-based policies are deterministic.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env.hanamikoji import ACTION_FEATURES, N_ACTIONS, HanamikojiGame

NEG_INF = -1e9


class ActorCritic(nn.Module):
    """
    Shared state encoder -> (policy logits over 534 actions, state value).
    arch="mlp":   logits from a linear layer (one output per action)
    arch="embed": logits = phi(s) . psi(a) using the static action features
    """

    def __init__(self, arch: str = "mlp", hidden: int = 256, embed: int = 64):
        super().__init__()
        self.arch = arch
        self.body = nn.Sequential(
            nn.Linear(HanamikojiGame.OBS_SIZE, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.value_head = nn.Linear(hidden, 1)
        if arch == "embed":
            self.phi = nn.Linear(hidden, embed)
            self.action_enc = nn.Sequential(
                nn.Linear(ACTION_FEATURES.shape[1], 64), nn.Tanh(), nn.Linear(64, embed))
            self.register_buffer("action_feats", torch.as_tensor(ACTION_FEATURES))
        else:
            self.policy_head = nn.Linear(hidden, N_ACTIONS)

    def forward(self, obs, mask):
        h = self.body(obs)
        if self.arch == "embed":
            logits = self.phi(h) @ self.action_enc(self.action_feats).T
        else:
            logits = self.policy_head(h)
        logits = logits.masked_fill(~mask, NEG_INF)
        return logits, self.value_head(h).squeeze(-1)


class PPOAgent:
    def __init__(self, arch="mlp", hidden=256, lr=3e-4, gamma=0.99, lam=0.95, clip=0.2,
                 epochs=4, minibatch=256, ent_coef=0.01, vf_coef=0.5, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = ActorCritic(arch, hidden)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.minibatch = epochs, minibatch
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.deterministic = False  # set True to play the most likely action

    # ------------------------------------------------------------- acting
    @torch.no_grad()
    def policy_step(self, obs, mask):
        logits, value = self.net(torch.as_tensor(obs).unsqueeze(0),
                                 torch.as_tensor(mask).unsqueeze(0))
        dist = Categorical(logits=logits)
        a = logits.argmax(-1) if self.deterministic else dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(value.item())

    def act(self, game, player):
        """Interface used by eval.evaluate.match and by the self-play opponent pool."""
        a, _, _ = self.policy_step(game.observation(player), game.action_mask())
        return a

    def snapshot(self) -> "PPOAgent":
        """Frozen copy of the current policy (for the self-play league)."""
        frozen = PPOAgent.__new__(PPOAgent)
        frozen.net = copy.deepcopy(self.net).eval()
        frozen.deterministic = False
        return frozen

    # ----------------------------------------------------------- learning
    def update(self, buf) -> dict:
        obs = torch.as_tensor(np.asarray(buf["obs"], np.float32))
        masks = torch.as_tensor(np.asarray(buf["mask"], bool))
        acts = torch.as_tensor(np.asarray(buf["act"], np.int64))
        old_logp = torch.as_tensor(np.asarray(buf["logp"], np.float32))
        adv, ret = self._gae(buf)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = len(acts)
        stats = {"pg_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}
        n_batches = 0
        for _ in range(self.epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, self.minibatch):
                ix = torch.as_tensor(perm[start:start + self.minibatch])
                logits, values = self.net(obs[ix], masks[ix])
                dist = Categorical(logits=logits)
                logp = dist.log_prob(acts[ix])
                ratio = torch.exp(logp - old_logp[ix])
                s1 = ratio * adv_t[ix]
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[ix]
                pg_loss = -torch.min(s1, s2).mean()
                v_loss = ((values - ret_t[ix]) ** 2).mean()
                # entropy only over legal actions (masked logits ~ -inf have prob 0)
                probs = dist.probs
                entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1).mean()
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats["pg_loss"] += float(pg_loss.item())
                stats["v_loss"] += float(v_loss.item())
                stats["entropy"] += float(entropy.item())
                n_batches += 1
        return {k: v / max(1, n_batches) for k, v in stats.items()}

    def _gae(self, buf):
        """Generalised Advantage Estimation (lambda-return mix of n-step TD errors)."""
        rew = np.asarray(buf["rew"], np.float32)
        val = np.asarray(buf["val"], np.float32)
        done = np.asarray(buf["done"], np.float32)
        last_val = buf["last_val"]
        n = len(rew)
        adv = np.zeros(n, np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = last_val if t == n - 1 else val[t + 1]
            nonterminal = 1.0 - done[t]
            delta = rew[t] + self.gamma * next_val * nonterminal - val[t]
            gae = delta + self.gamma * self.lam * nonterminal * gae
            adv[t] = gae
        return adv, adv + val

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
