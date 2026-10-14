import numpy as np,pandas as pd, os
from .environment import LoadBalancingEnv
from .baselines import ShortestPathPolicy,RoundRobinPolicy,LeastLoadedPolicy,RandomPolicy
from .agent import ActorCriticAgent
from .supervised import RFPolicy,LSTMPolicy

def run_policy(env,policy,episodes=1,algorithm="baseline"):
    rows=[]
    for ep in range(episodes):
        s=env.reset(); total=0
        while True:
            if hasattr(policy,"select_action"): a=policy.select_action(s,env.valid_actions(),evaluate=True)
            else: a=policy.select(env)
            ns,r,d,info=env.step(a); total+=r
            rows.append({**info,"episode":ep,"algorithm":algorithm,"total_reward":total})
            s=ns
            if d: break
    return rows

def collect_supervised_dataset(cfg,seeds=(1,2,3),scenario="medium",steps=50):
    X=[]; y=[]
    env=LoadBalancingEnv(cfg,seed=seeds[0],scenario=scenario)
    for seed in seeds:
        env=LoadBalancingEnv(cfg,seed=seed,scenario=scenario); s=env.reset()
        for _ in range(steps):
            utils=[env.topology.path_utilization(p) for p in env.paths]; a=int(np.argmin(utils)); X.append(s.copy()); y.append(a); s,_,d,_=env.step(a)
            if d: break
    return np.asarray(X),np.asarray(y)
