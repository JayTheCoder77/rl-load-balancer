import sys,os,json
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.agent import ActorCriticAgent
import pandas as pd
cfg=Config.load().raw; rcfg=cfg["rl"]; agent=ActorCriticAgent(15,3,rcfg,cfg["seed"]); rows=[]
for ep in range(cfg["simulation"]["episodes"]):
    env=LoadBalancingEnv(cfg,seed=cfg["seed"]+ep,scenario="dynamic"); s=env.reset(); total=0
    while True:
        a=agent.select_action(s,env.valid_actions()); ns,r,d,info=env.step(a); agent.remember(s,a,r,ns,d); agent.update(rcfg["batch_size"]); total+=r; rows.append({"episode":ep,"step":len(rows),"reward":r,"total_reward":total,**info}); s=ns
        if d: break
    if (ep+1)%10==0: print(f"Episode {ep+1}: reward={total:.4f}")
os.makedirs("results",exist_ok=True); agent.save("results/actor_critic.pt"); pd.DataFrame(rows).to_csv("results/actor_critic_training.csv",index=False); print("saved results/actor_critic.pt")
