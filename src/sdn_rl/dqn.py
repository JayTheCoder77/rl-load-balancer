import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from .replay import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    """Lightweight value-based DQN baseline for A2C vs. DQN ablation (DRL-R & AQROM)."""

    def __init__(self, state_dim, action_dim, cfg, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.eps = float(cfg.get("epsilon_start", 1.0))
        self.eps_end = float(cfg.get("epsilon_end", 0.05))
        self.eps_decay = float(cfg.get("epsilon_decay", 0.995))
        self.target_update_steps = int(cfg.get("target_update_steps", 50))
        hidden = int(cfg.get("hidden", 128))
        lr = float(cfg.get("dqn_lr", cfg.get("critic_lr", 0.001)))

        self.q_net = QNetwork(self.state_dim, self.action_dim, hidden)
        self.target_net = QNetwork(self.state_dim, self.action_dim, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.opt = Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(int(cfg.get("buffer_size", 30000)))
        self._steps = 0

    def select_action(self, state, valid_actions, evaluate=False):
        if (not evaluate) and random.random() < self.eps:
            return int(random.choice(valid_actions))
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            q_vals = self.q_net(x)[0]
            mask = torch.full_like(q_vals, -1e9)
            mask[valid_actions] = 0.0
            return int(torch.argmax(q_vals + mask).item())

    def remember(self, *x):
        self.buffer.add(*x)

    def update(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        s, a, r, ns, d = zip(*self.buffer.sample(batch_size))
        s = torch.tensor(np.asarray(s), dtype=torch.float32)
        ns = torch.tensor(np.asarray(ns), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.long).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32).unsqueeze(1)
        d = torch.tensor(d, dtype=torch.float32).unsqueeze(1)

        q_sa = self.q_net(s).gather(1, a)
        with torch.no_grad():
            next_q = self.target_net(ns).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * (1.0 - d) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.opt.step()

        self._steps += 1
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        if self._steps % self.target_update_steps == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return {"dqn_loss": float(loss.item()), "epsilon": self.eps}

    def save(self, path):
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "q_net": self.q_net.state_dict(),
            },
            path,
        )

    def load(self, path):
        c = torch.load(path, map_location="cpu")
        self.q_net.load_state_dict(c["q_net"])
        self.target_net.load_state_dict(c["q_net"])
