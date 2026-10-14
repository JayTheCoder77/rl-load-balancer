import numpy as np
import torch
from .baselines import LeastLoadedPolicy
from .supervised import RFPolicy, LSTMPolicy
from .bayesian import BayesianContext
from .advanced import MetaContext

class RFWrapper:
    def __init__(self, model): self.model=model
    def select(self, env):
        a=self.model.select(env._state(),env.valid_actions()); return int(a if a in env.valid_actions() else 0)

class LSTMWrapper:
    def __init__(self, model, history=5): self.model=model; self.history=history; self.states=[]
    def reset(self): self.states=[]
    def select(self, env):
        self.states.append(env._state().copy()); self.states=self.states[-self.history:]
        x=np.asarray(self.states)
        if len(x)<self.history: x=np.pad(x,((self.history-len(x),0),(0,0)))
        a=int(self.model.predict(x[None,:,:])[0]); return a if a in env.valid_actions() else 0

class BayesianPolicy:
    """Bayesian congestion context + heuristic route selection ablation."""
    def __init__(self,bn): self.bn=bn
    def select(self,env):
        d=env._state_dict(); regime=self.bn.predict_regime(d['mean_utilization'],d['packet_loss'],d['latency'])
        utils=[env.topology.path_utilization(p) for p in env.paths]
        # Conservative regime-aware policy: under congestion select least-loaded; otherwise shortest.
        if regime>=1: return int(np.argmin(utils))
        return int(min(range(len(env.paths)),key=lambda i:len(env.paths[i])))

class MetaContextPolicy:
    """Lightweight meta-RL-inspired adaptation using recent reward context."""
    def __init__(self, base_policy, history=5): self.base=base_policy; self.ctx=MetaContext(history)
    def reset(self): self.ctx=MetaContext(self.ctx.k)
    def select(self,env):
        a=self.base.select_action(env._state(),env.valid_actions(),evaluate=True)
        # Context changes the decision only when recent rewards indicate degradation.
        if self.ctx.history and np.mean([x[2] for x in self.ctx.history]) < -0.2:
            utils=[env.topology.path_utilization(p) for p in env.paths]
            a=int(np.argmin(utils))
        return a
    def observe(self,state,action,reward): self.ctx.add(state,action,reward)
