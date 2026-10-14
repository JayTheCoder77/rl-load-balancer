import sys,os,pandas as pd,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.bayesian import BayesianContext
cfg=Config.load().raw; rows=[]
for seed in cfg["experiments"]["seeds"][:5]:
    env=LoadBalancingEnv(cfg,seed=seed,scenario="dynamic"); env.reset()
    for _ in range(60):
        s,r,d,info=env.step(np.random.randint(0,3)); rows.append({"util":info["mean_utilization"],"loss":info["packet_loss"],"lat":info["latency"]})
        if d: break
df=pd.DataFrame(rows); df["util_bin"]=np.digitize(df.util,[.33,.66]); df["loss_bin"]=np.digitize(df.packet_loss,[1,5]); df["lat_bin"]=np.digitize(df.latency,[10,50]); df["regime"]=((df.util_bin+df.loss_bin+df.lat_bin)>=3).astype(int); bc=BayesianContext().fit(df); print("Bayesian context model fitted",bc.model.edges()); df.to_csv("results/bayesian_dataset.csv",index=False)
