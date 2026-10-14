"""Small reproducible sweep. Increase grids for final tuning."""
import sys,os,itertools,numpy as np,pandas as pd
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','src'))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.agent import ActorCriticAgent
cfg=Config.load().raw; rows=[]
for lr,entropy in itertools.product([1e-4,3e-4,1e-3],[0.0,0.01,0.05]):
    c=dict(cfg['rl']); c['actor_lr']=lr; c['critic_lr']=lr*3; c['entropy_weight']=entropy
    ac=ActorCriticAgent(15,3,c,42); rewards=[]
    for ep in range(10):
        e=LoadBalancingEnv(cfg,seed=100+ep,scenario='dynamic'); s=e.reset(); total=0
        while True:
            a=ac.select_action(s,e.valid_actions()); ns,r,d,_=e.step(a); ac.remember(s,a,r,ns,d); ac.update(32); total+=r; s=ns
            if d: break
        rewards.append(total)
    rows.append({'actor_lr':lr,'critic_lr':lr*3,'entropy':entropy,'mean_reward':np.mean(rewards),'std_reward':np.std(rewards)})
df=pd.DataFrame(rows); df.to_csv('results/hyperparameter_sweep.csv',index=False); print(df.sort_values('mean_reward',ascending=False))
