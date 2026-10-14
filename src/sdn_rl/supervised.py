import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import torch
from torch import nn
class RFPolicy:
    def __init__(self,n_estimators=200,seed=42): self.model=RandomForestClassifier(n_estimators=n_estimators,random_state=seed,class_weight="balanced")
    def fit(self,X,y): self.model.fit(X,y); return self
    def select(self,state,valid): return int(self.model.predict(np.asarray(state).reshape(1,-1))[0])
    def save(self,path): import joblib; joblib.dump(self.model,path)
    def load(self,path): import joblib; self.model=joblib.load(path); return self
class LSTMClassifier(nn.Module):
    def __init__(self,input_dim,hidden=64,actions=3): super().__init__(); self.lstm=nn.LSTM(input_dim,hidden,batch_first=True); self.fc=nn.Linear(hidden,actions)
    def forward(self,x): h,_=self.lstm(x); return self.fc(h[:,-1])
class LSTMPolicy:
    def __init__(self,input_dim,actions=3,hidden=64,seed=42): torch.manual_seed(seed); self.model=LSTMClassifier(input_dim,hidden,actions); self.actions=actions
    def fit(self,X,y,epochs=10,lr=1e-3):
        X=torch.tensor(np.asarray(X),dtype=torch.float32); y=torch.tensor(y,dtype=torch.long); opt=torch.optim.Adam(self.model.parameters(),lr=lr); loss=nn.CrossEntropyLoss()
        for _ in range(epochs): opt.zero_grad(); l=loss(self.model(X),y); l.backward(); opt.step()
        return float(l.item())
    def predict(self,X):
        with torch.no_grad(): return self.model(torch.tensor(np.asarray(X),dtype=torch.float32)).argmax(1).numpy()
    def save(self,path): torch.save(self.model.state_dict(),path)
