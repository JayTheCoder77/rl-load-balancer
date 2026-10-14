from dataclasses import dataclass
import numpy as np
@dataclass
class Flow:
    flow_id:int; src:str; dst:str; size_kb:float; created_at:float; priority:int=1
class TrafficGenerator:
    def __init__(self,cfg,seed=42): self.cfg=cfg; self.rng=np.random.default_rng(seed); self.i=0
    def rate_for(self,scenario):
        base=self.cfg["mean_interarrival"]
        return {"low":max(base*3,0.2),"medium":base,"high":max(base*0.35,0.03),"burst":base,"periodic":base,"dynamic":base}.get(scenario,base)
    def next_flow(self,now,scenario="medium"):
        mean=self.rate_for(scenario)
        if scenario=="burst" and self.rng.random()<self.cfg.get("burst_probability",0.1): mean/=self.cfg.get("burst_multiplier",5)
        if scenario=="periodic": mean *= (0.45 if int(now)%10<5 else 1.8)
        if scenario=="dynamic": mean *= (0.3 if int(now/5)%2==0 else 2.2)
        self.i+=1
        size=self.cfg["packet_size_kb"]*float(self.rng.lognormal(0,0.15))
        return Flow(self.i,"h0","h1",size,now,self.cfg.get("priority",1)), float(self.rng.exponential(max(mean,0.005)))
