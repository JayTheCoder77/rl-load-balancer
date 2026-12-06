import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from .models import Actor, Critic
from .replay import ReplayBuffer


class ActorCriticAgent:
    """Advantage Actor-Critic (A2C) agent with live policy & state-value telemetry."""

    def __init__(self, state_dim, action_dim, cfg, seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.gamma = float(cfg["gamma"])
        self.entropy_weight = float(cfg["entropy_weight"])
        self.actor = Actor(self.state_dim, self.action_dim, cfg["hidden"])
        self.critic = Critic(self.state_dim, self.action_dim, cfg["hidden"])
        self.actor_opt = Adam(self.actor.parameters(), lr=cfg["actor_lr"])
        self.critic_opt = Adam(self.critic.parameters(), lr=cfg["critic_lr"])
        self.buffer = ReplayBuffer(cfg["buffer_size"])

    def _masked_dist(self, state_tensor, valid_actions=None):
        logits = self.actor(state_tensor)
        if valid_actions is not None:
            mask = torch.full_like(logits, -1e9)
            mask[..., valid_actions] = 0.0
            logits = logits + mask
        return torch.distributions.Categorical(logits=logits)

    def select_action(self, state, valid_actions, evaluate=False):
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            dist = self._masked_dist(x, valid_actions)
            if evaluate:
                return int(torch.argmax(dist.probs[0]).item())
            return int(dist.sample()[0].item())

    def action_probs(self, state, valid_actions=None):
        """Return live actor action probability distribution pi(a|s)."""
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            dist = self._masked_dist(x, valid_actions)
            return dist.probs[0].cpu().numpy().astype(float)

    def state_value(self, state, valid_actions=None):
        """Return critic state-value estimate V(s) = E_{a~pi}[Q(s, a)]."""
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            dist = self._masked_dist(x, valid_actions)
            probs = dist.probs[0]
            v = 0.0
            for a in range(self.action_dim):
                oh = F.one_hot(torch.tensor([a]), num_classes=self.action_dim).float()
                q_val = float(self.critic(x, oh)[0, 0].item())
                v += float(probs[a].item()) * q_val
            return float(v)

    def inspect(self, state, valid_actions=None, evaluate=True):
        """Return (action, pi(a|s), V(s)) in one pass for real-time telemetry."""
        with torch.no_grad():
            x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            dist = self._masked_dist(x, valid_actions)
            probs = dist.probs[0]
            action = int(torch.argmax(probs).item()) if evaluate else int(dist.sample()[0].item())
            v = 0.0
            for a in range(self.action_dim):
                oh = F.one_hot(torch.tensor([a]), num_classes=self.action_dim).float()
                v += float(probs[a].item()) * float(self.critic(x, oh)[0, 0].item())
            return action, probs.cpu().numpy().astype(float), float(v)

    def remember(self, *x):
        self.buffer.add(*x)

    def update(self, batch_size):
        if len(self.buffer) < batch_size:
            return None
        s, a, r, ns, d = zip(*self.buffer.sample(batch_size))
        s = torch.tensor(np.asarray(s), dtype=torch.float32)
        ns = torch.tensor(np.asarray(ns), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.long)
        r = torch.tensor(r, dtype=torch.float32).unsqueeze(1)
        d = torch.tensor(d, dtype=torch.float32).unsqueeze(1)

        oh = F.one_hot(a, num_classes=self.action_dim).float()
        q = self.critic(s, oh)

        with torch.no_grad():
            dist_n = torch.distributions.Categorical(logits=self.actor(ns))
            na = dist_n.sample()
            nq = self.critic(ns, F.one_hot(na, num_classes=self.action_dim).float())
            target = r + self.gamma * (1.0 - d) * nq

        cl = F.mse_loss(q, target)
        self.critic_opt.zero_grad()
        cl.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 5.0)
        self.critic_opt.step()

        # Advantage A(s, a) = Q(s, a) - V(s) for lower-variance A2C updates
        dist = torch.distributions.Categorical(logits=self.actor(s))
        sa = dist.sample()
        sq = self.critic(s, F.one_hot(sa, num_classes=self.action_dim).float()).detach()
        with torch.no_grad():
            probs = dist.probs
            v_s = torch.zeros_like(sq)
            for idx in range(self.action_dim):
                oh_i = F.one_hot(torch.full_like(sa, idx), num_classes=self.action_dim).float()
                v_s += probs[:, idx:idx + 1] * self.critic(s, oh_i)
            adv = sq - v_s

        al = -(dist.log_prob(sa).unsqueeze(1) * adv).mean() - self.entropy_weight * dist.entropy().mean()
        self.actor_opt.zero_grad()
        al.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()
        return {"actor_loss": float(al.item()), "critic_loss": float(cl.item())}

    def save(self, path):
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            path,
        )

    def load(self, path):
        c = torch.load(path, map_location="cpu")
        if "state_dim" in c and (c["state_dim"] != self.state_dim or c["action_dim"] != self.action_dim):
            raise ValueError(
                f"Checkpoint shape ({c['state_dim']}, {c['action_dim']}) "
                f"does not match agent ({self.state_dim}, {self.action_dim})."
            )
        self.actor.load_state_dict(c["actor"])
        self.critic.load_state_dict(c["critic"])


class ContextActorCriticAgent(ActorCriticAgent):
    """Meta-RL-inspired context conditioning: recent state history is summarized before policy selection."""

    def __init__(self, state_dim, action_dim, cfg, seed=42, context_dim=16):
        super().__init__(state_dim + context_dim, action_dim, cfg, seed)
        self.context_dim = context_dim
