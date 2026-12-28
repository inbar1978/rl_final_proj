"""
DQN / Double DQN agent with action masking for Hanamikoji.

Course link: lectures 7-8 (function approximation, neural Q-learning) and
lecture 6 (Double Q-learning to reduce maximisation bias).

Key ideas:
- Q-network maps the 91-dim observation to 534 Q-values (one per action).
- Illegal actions are masked: their Q-value is set to -inf before argmax,
  both when acting and when computing the bootstrap target max_a' Q(s', a').
- Experience replay + a target network stabilise learning.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.hanamikoji import ACTION_FEATURES, N_ACTIONS, HanamikojiGame

NEG_INF = -1e9


class QNetwork(nn.Module):
    def __init__(self, obs_size: int = HanamikojiGame.OBS_SIZE, n_actions: int = N_ACTIONS,
                 hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class EmbedQNetwork(nn.Module):
    """
    Action-embedding Q-network (our extension of the "action-out" net of lecture 7):
        Q(s, a) = V(s) + phi(s) . psi(a)
    phi(s): state encoder; psi(a): encoder of the action's static features
    (which cards it moves, see ACTION_FEATURES). Actions that move similar cards
    get similar embeddings, so what is learned about one action transfers to
    similar ones. Still one forward pass gives all 534 Q-values.
    """

    def __init__(self, obs_size: int = HanamikojiGame.OBS_SIZE, hidden: int = 256, embed: int = 64):
        super().__init__()
        self.state_enc = nn.Sequential(
            nn.Linear(obs_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.phi = nn.Linear(hidden, embed)
        self.value = nn.Linear(hidden, 1)
        self.action_enc = nn.Sequential(
            nn.Linear(ACTION_FEATURES.shape[1], 64), nn.ReLU(),
            nn.Linear(64, embed),
        )
        self.register_buffer("action_feats", torch.as_tensor(ACTION_FEATURES))

    def forward(self, x):
        h = self.state_enc(x)
        psi = self.action_enc(self.action_feats)          # (534, embed)
        return self.value(h) + self.phi(h) @ psi.T         # (batch, 534)


def make_qnet(arch: str, hidden: int) -> nn.Module:
    if arch == "embed":
        return EmbedQNetwork(hidden=hidden)
    return QNetwork(hidden=hidden)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_size: int, n_actions: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_size), np.float32)
        self.next_obs = np.zeros((capacity, obs_size), np.float32)
        self.next_mask = np.zeros((capacity, n_actions), bool)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.idx = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, next_mask, done):
        i = self.idx
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.next_mask[i], self.dones[i] = next_obs, next_mask, done
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ix = np.random.randint(0, self.size, size=batch_size)
        return (self.obs[ix], self.actions[ix], self.rewards[ix],
                self.next_obs[ix], self.next_mask[ix], self.dones[ix])


class DQNAgent:
    def __init__(self, lr: float = 1e-3, gamma: float = 0.99, hidden: int = 256,
                 buffer_size: int = 100_000, batch_size: int = 128, double: bool = True,
                 device: str = "cpu", seed: int = 0, arch: str = "mlp"):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = random.Random(seed)
        self.device = torch.device(device)
        self.q = make_qnet(arch, hidden).to(self.device)
        self.q_target = make_qnet(arch, hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma = gamma
        self.batch_size = batch_size
        self.double = double
        self.buffer = ReplayBuffer(buffer_size, HanamikojiGame.OBS_SIZE, N_ACTIONS)
        self.epsilon = 0.0  # used by act(); training loop sets it

    # ------------------------------------------------------------- acting
    def greedy_action(self, obs: np.ndarray, mask: np.ndarray) -> int:
        with torch.no_grad():
            q = self.q(torch.as_tensor(obs, device=self.device).unsqueeze(0)).squeeze(0).cpu().numpy()
        q[~mask] = NEG_INF
        return int(q.argmax())

    def select_action(self, obs, mask, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy_action(obs, mask)

    def act(self, game, player) -> int:
        """Interface used by eval.evaluate.match (greedy unless self.epsilon > 0)."""
        return self.select_action(game.observation(player), game.action_mask(), self.epsilon)

    # ----------------------------------------------------------- learning
    def update(self) -> float:
        obs, act, rew, nobs, nmask, done = self.buffer.sample(self.batch_size)
        d = self.device
        obs = torch.as_tensor(obs, device=d)
        act = torch.as_tensor(act, device=d)
        rew = torch.as_tensor(rew, device=d)
        nobs = torch.as_tensor(nobs, device=d)
        nmask = torch.as_tensor(nmask, device=d)
        done = torch.as_tensor(done, device=d)

        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next_target = self.q_target(nobs).masked_fill(~nmask, NEG_INF)
            if self.double:
                # Double DQN: online net chooses a', target net evaluates it
                a_star = self.q(nobs).masked_fill(~nmask, NEG_INF).argmax(1, keepdim=True)
                q_next = q_next_target.gather(1, a_star).squeeze(1)
            else:
                q_next = q_next_target.max(1).values
            # no bootstrap after a real game end, and none from a state with no legal
            # action (a truncated game is over too: there is no next decision to value)
            no_next = (done > 0) | ~nmask.any(1)
            q_next = torch.where(no_next, torch.zeros_like(q_next), q_next)
            target = rew + self.gamma * q_next

        loss = F.smooth_l1_loss(q_sa, target)  # Huber loss
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())

    def sync_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    def save(self, path: str):
        torch.save(self.q.state_dict(), path)

    def load(self, path: str):
        self.q.load_state_dict(torch.load(path, map_location=self.device))
        self.sync_target()
