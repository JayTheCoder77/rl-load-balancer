import random,numpy as np,torch
import torch.nn.functional as F
from torch.optim import Adam
from .models import Actor,Critic
from .replay import ReplayBuffer
class ActorCriticAgent:
    def __init__(self,state_dim,action_dim,cfg,seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); self.action_dim=action_dim; self.gamma=cfg["gamma"]; self.entropy_weight=cfg["entropy_weight"]; self.actor=Actor(state_dim,action_dim,cfg["hidden"]); self.critic=Critic(state_dim,action_dim,cfg["hidden"]); self.actor_opt=Adam(self.actor.parameters(),lr=cfg["actor_lr"]); self.critic_opt=Adam(self.critic.parameters(),lr=cfg["critic_lr"]); self.buffer=ReplayBuffer(cfg["buffer_size"])
    def select_action(self,state,valid_actions,evaluate=False):
        x=torch.tensor(state,dtype=torch.float32).unsqueeze(0); logits=self.actor(x)[0]; mask=torch.full_like(logits,-1e9); mask[valid_actions]=0; dist=torch.distributions.Categorical(logits=logits+mask); return int(torch.argmax(dist.probs).item()) if evaluate else int(dist.sample().item())
    def remember(self,*x): self.buffer.add(*x)
    def update(self,batch_size):
        if len(self.buffer)<batch_size:return None
        s,a,r,ns,d=zip(*self.buffer.sample(batch_size)); s=torch.tensor(np.asarray(s),dtype=torch.float32); ns=torch.tensor(np.asarray(ns),dtype=torch.float32); a=torch.tensor(a); r=torch.tensor(r,dtype=torch.float32).unsqueeze(1); d=torch.tensor(d,dtype=torch.float32).unsqueeze(1); oh=F.one_hot(a,num_classes=self.action_dim).float(); q=self.critic(s,oh)
        with torch.no_grad():
            distn=torch.distributions.Categorical(logits=self.actor(ns)); na=distn.sample(); nq=self.critic(ns,F.one_hot(na,num_classes=self.action_dim).float()); target=r+self.gamma*(1-d)*nq
        cl=F.mse_loss(q,target); self.critic_opt.zero_grad(); cl.backward(); torch.nn.utils.clip_grad_norm_(self.critic.parameters(),5); self.critic_opt.step()
        dist=torch.distributions.Categorical(logits=self.actor(s)); sa=dist.sample(); sq=self.critic(s,F.one_hot(sa,num_classes=self.action_dim).float()); al=-(dist.log_prob(sa).unsqueeze(1)*sq.detach()).mean()-self.entropy_weight*dist.entropy().mean(); self.actor_opt.zero_grad(); al.backward(); torch.nn.utils.clip_grad_norm_(self.actor.parameters(),5); self.actor_opt.step(); return {"actor_loss":float(al.item()),"critic_loss":float(cl.item())}
    def save(self,path): torch.save({"actor":self.actor.state_dict(),"critic":self.critic.state_dict()},path)
    def load(self,path): c=torch.load(path,map_location="cpu"); self.actor.load_state_dict(c["actor"]); self.critic.load_state_dict(c["critic"])

class ContextActorCriticAgent(ActorCriticAgent):
    """Meta-RL-inspired context conditioning: recent state history is summarized before policy selection."""
    def __init__(self,state_dim,action_dim,cfg,seed=42,context_dim=16): super().__init__(state_dim+context_dim,action_dim,cfg,seed); self.context_dim=context_dim
