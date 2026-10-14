import torch
from torch import nn
class Actor(nn.Module):
    def __init__(self,state_dim,action_dim,hidden=128): super().__init__(); self.net=nn.Sequential(nn.Linear(state_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,action_dim))
    def forward(self,x): return self.net(x)
class Critic(nn.Module):
    def __init__(self,state_dim,action_dim,hidden=128): super().__init__(); self.net=nn.Sequential(nn.Linear(state_dim+action_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
    def forward(self,s,a): return self.net(torch.cat([s,a],dim=-1))
class ContextEncoder(nn.Module):
    def __init__(self,input_dim,context_dim=32,hidden=64): super().__init__(); self.gru=nn.GRU(input_dim,hidden,batch_first=True); self.fc=nn.Linear(hidden,context_dim)
    def forward(self,x): h,_=self.gru(x); return self.fc(h[:,-1])
