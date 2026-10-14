import sys,os,numpy as np,pandas as pd
sys.path.insert(0,os.path.join(os.path.dirname(__file__),'..','src'))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import ShortestPathPolicy,RoundRobinPolicy,LeastLoadedPolicy,RandomPolicy
from sdn_rl.agent import ActorCriticAgent
from sdn_rl.supervised import RFPolicy,LSTMPolicy
from sdn_rl.bayesian import BayesianContext
from sdn_rl.advanced_policies import RFWrapper,LSTMWrapper,BayesianPolicy,MetaContextPolicy
from sdn_rl.experiments import collect_supervised_dataset

cfg=Config.load().raw; os.makedirs('results',exist_ok=True)
# Train reusable supervised models.
X,y=collect_supervised_dataset(cfg,seeds=cfg['experiments']['seeds'][:5],scenario='dynamic',steps=100)
rf=RFPolicy().fit(X,y)
seq=[]
for i in range(len(X)):
    h=X[max(0,i-4):i+1]
    if len(h)<5: h=np.pad(h,((5-len(h),0),(0,0)))
    seq.append(h)
lstm=LSTMPolicy(X.shape[1]); lstm.fit(np.asarray(seq),y,epochs=20)
# Bayesian context data.
brows=[]
for seed in cfg['experiments']['seeds'][:5]:
    e=LoadBalancingEnv(cfg,seed=seed,scenario='dynamic'); e.reset()
    for _ in range(60):
        _,_,d,info=e.step(np.random.default_rng(seed+_).integers(0,3)); brows.append({'util_bin':int(np.digitize(info['mean_utilization'],[.33,.66])),'loss_bin':int(np.digitize(info['packet_loss'],[1,5])),'lat_bin':int(np.digitize(info['latency'],[10,50]))})
        if d: break
bdf=pd.DataFrame(brows); bdf['regime']=((bdf.util_bin+bdf.loss_bin+bdf.lat_bin)>=3).astype(int); bn=BayesianContext().fit(bdf)
rows=[]
for scenario in cfg['experiments']['scenarios']:
    # Train RL on the scenario.
    ac=ActorCriticAgent(15,3,cfg['rl'],cfg['seed']+sum(map(ord,scenario)))
    for ep in range(20):
        e=LoadBalancingEnv(cfg,seed=cfg['seed']+ep,scenario=scenario); s=e.reset()
        while True:
            a=ac.select_action(s,e.valid_actions()); ns,r,d,info=e.step(a); ac.remember(s,a,r,ns,d); ac.update(32); s=ns
            if d: break
    policies=[('shortest_path',ShortestPathPolicy()),('round_robin',RoundRobinPolicy()),('least_loaded',LeastLoadedPolicy()),('random',RandomPolicy(123)),('random_forest',RFWrapper(rf)),('lstm',LSTMWrapper(lstm)),('bayesian_context',BayesianPolicy(bn)),('actor_critic',ac),('meta_actor_critic',MetaContextPolicy(ac))]
    for seed in cfg['experiments']['seeds']:
        for name,policy in policies:
            e=LoadBalancingEnv(cfg,seed=seed,scenario=scenario); s=e.reset()
            if hasattr(policy,'reset'): policy.reset()
            total=0
            while True:
                if name in ('actor_critic','meta_actor_critic'): a=policy.select_action(s,e.valid_actions(),evaluate=True) if name=='actor_critic' else policy.select(e)
                else: a=policy.select(e)
                ns,r,d,info=e.step(a); total+=r
                if name=='meta_actor_critic': policy.observe(s,a,r)
                s=ns
                if d: break
            rows.append({**info,'algorithm':name,'scenario':scenario,'seed':seed,'episode_reward':total})
    print('completed advanced',scenario)
df=pd.DataFrame(rows); df.to_csv('results/advanced_experiments.csv',index=False)
print(df.groupby('algorithm')[['throughput_mbps','latency','packet_loss','jitter','load_imbalance','sla_violations']].mean())
