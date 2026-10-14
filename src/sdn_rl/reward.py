import numpy as np
class RewardCalculator:
    def __init__(self,w): self.w=w
    def __call__(self,m):
        t=np.tanh(m["throughput_mbps"]/20); l=np.tanh(m["latency"]/50); p=np.tanh(m["packet_loss"]/10); j=np.tanh(m["jitter"]/20); i=np.tanh(m["load_imbalance"]); sla=np.tanh(m.get("sla_violations",0)/10)
        return float(self.w["throughput"]*t-self.w["latency"]*l-self.w["packet_loss"]*p-self.w["jitter"]*j-self.w["imbalance"]*i-self.w.get("sla",0)*sla)
