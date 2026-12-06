import sys,os
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import ShortestPathPolicy,RoundRobinPolicy,LeastLoadedPolicy,LeastConnectionsPolicy,RandomPolicy,ECMPHashPolicy
from sdn_rl.agent import ActorCriticAgent
import pandas as pd
cfg=Config.load().raw; out=[]; rcfg=cfg["rl"]
probe=LoadBalancingEnv(cfg,seed=cfg["seed"],scenario="mixed")
# Train one policy per scenario family, then evaluate it across all requested scenarios/seeds.
for scenario in cfg["experiments"]["scenarios"]:
    agent=ActorCriticAgent(probe.state_dim,probe.action_dim,rcfg,cfg["seed"]+sum(ord(c) for c in scenario)%1000)
    for ep in range(30):
        env=LoadBalancingEnv(cfg,seed=cfg["seed"]+ep,scenario=scenario); s=env.reset()
        while True:
            a=agent.select_action(s,env.valid_actions()); ns,r,d,info=env.step(a); agent.remember(s,a,r,ns,d); agent.update(32); s=ns
            if d: break
    for seed in cfg["experiments"]["seeds"]:
        policies=[("shortest_path",ShortestPathPolicy()),("round_robin",RoundRobinPolicy()),("ecmp_hash",ECMPHashPolicy()),("least_connections",LeastConnectionsPolicy()),("least_loaded",LeastLoadedPolicy()),("random",RandomPolicy(seed)),("actor_critic",agent)]
        for name,policy in policies:
            env=LoadBalancingEnv(cfg,seed=seed,scenario=scenario); s=env.reset(); total=0; n=0
            flow_router=policy.select_flow if isinstance(policy,ECMPHashPolicy) else None
            while True:
                a=policy.select_action(s,env.valid_actions(),True) if name=="actor_critic" else policy.select(env); s,r,d,info=env.step(a,flow_router=flow_router); total+=r; n+=1
                if d: break
            out.append({**info,"algorithm":name,"scenario":scenario,"seed":seed,"episode_reward":total,"control_steps":n})
    print("completed",scenario)
df=pd.DataFrame(out); os.makedirs("results",exist_ok=True); df.to_csv("results/full_experiments.csv",index=False); print(df.groupby("algorithm")[['throughput_mbps','latency','p95_latency','mice_fct_ms','elephant_fct_ms','packet_loss','jains_fairness','over_util_pct']].mean())
