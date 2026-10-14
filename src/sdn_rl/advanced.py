import numpy as np
class MigrationManager:
    def __init__(self,cost_ms=5.0): self.cost_ms=cost_ms; self.migrations=0; self.cost=0.0
    def migrate(self,src,dst):
        if src==dst:return 0.0
        self.migrations+=1; self.cost+=self.cost_ms; return self.cost_ms
class ControllerLoadBalancer:
    def __init__(self,n=2): self.n=n; self.loads=np.zeros(n)
    def assign(self,controller_id=None):
        i=int(np.argmin(self.loads)) if controller_id is None else controller_id%self.n; self.loads[i]+=1; return i
    def release(self,i): self.loads[i]=max(0,self.loads[i]-1)
class MetaContext:
    def __init__(self,k=5): self.k=k; self.history=[]
    def add(self,state,action,reward): self.history.append((np.asarray(state),action,reward)); self.history=self.history[-self.k:]
    def vector(self,state_dim):
        if not self.history:return np.zeros(state_dim)
        rewards=[x[2] for x in self.history]; return np.full(state_dim,np.mean(rewards),dtype=np.float32)
