import numpy as np
from .advanced import MetaContext


class RFWrapper:
    def __init__(self, model):
        self.model = model

    def select(self, env):
        a = self.model.select(env._state(), env.valid_actions())
        return int(a if a in env.valid_actions() else 0)


class LSTMWrapper:
    def __init__(self, model, history=5):
        self.model = model
        self.history = history
        self.states = []

    def reset(self):
        self.states = []

    def select(self, env):
        self.states.append(env._state().copy())
        self.states = self.states[-self.history:]
        x = np.asarray(self.states)
        if len(x) < self.history:
            x = np.pad(x, ((self.history - len(x), 0), (0, 0)))
        a = int(self.model.predict(x[None, :, :])[0])
        return a if a in env.valid_actions() else 0


class BayesianPolicy:
    """Bayesian congestion context + heuristic server selection ablation."""

    def __init__(self, bn):
        self.bn = bn

    def select(self, env):
        d = env._state_dict()
        regime = self.bn.predict_regime(d["mean_utilization"], d["packet_loss"], d["latency"])
        loads = env.server_loads()
        if regime >= 1:
            return int(np.argmin(loads))
        paths = getattr(env, "server_paths", env.paths)
        return int(min(range(len(paths)), key=lambda i: len(paths[i])))


class MetaContextPolicy:
    """Lightweight meta-RL-inspired adaptation using recent reward context."""

    def __init__(self, base_policy, history=5):
        self.base = base_policy
        self.ctx = MetaContext(history)

    def reset(self):
        self.ctx = MetaContext(self.ctx.k)

    def select(self, env):
        a = self.base.select_action(env._state(), env.valid_actions(), evaluate=True)
        if self.ctx.history and np.mean([x[2] for x in self.ctx.history]) < -0.2:
            a = int(np.argmin(env.server_loads()))
        return a

    def observe(self, state, action, reward):
        self.ctx.add(state, action, reward)
