class SDNController:
    """Centralized controller abstraction; no OpenFlow/Mininet dependency."""
    def __init__(self,topology,controller_id="c0"): self.topology=topology; self.controller_id=controller_id; self.flow_table={}; self.decisions=[]
    def install_route(self,flow_id,path,now=0.0): self.flow_table[flow_id]=list(path); self.decisions.append((now,flow_id,list(path)))
    def get_route(self,flow_id): return self.flow_table.get(flow_id)
    def reset(self): self.flow_table.clear(); self.decisions.clear()

class MultiControllerFabric:
    def __init__(self,topology,n=2): self.controllers=[SDNController(topology,f"c{i}") for i in range(n)]
    def choose(self,src): return self.controllers[hash(src)%len(self.controllers)]
    def reset(self): [c.reset() for c in self.controllers]
