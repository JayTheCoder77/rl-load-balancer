import sys,os,numpy as np,pandas as pd
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
from sdn_rl.config import Config
from sdn_rl.experiments import collect_supervised_dataset
from sdn_rl.supervised import RFPolicy,LSTMPolicy
cfg=Config.load().raw; X,y=collect_supervised_dataset(cfg,seeds=cfg["experiments"]["seeds"][:5],scenario="dynamic",steps=80); pd.DataFrame(X).assign(label=y).to_csv("results/supervised_dataset.csv",index=False)
rf=RFPolicy().fit(X,y); rf.save("results/random_forest.joblib"); print("RF training accuracy",(rf.model.predict(X)==y).mean())
seq=np.stack([X[max(0,i-4):i+1] if i>=4 else np.pad(X[:i+1],((5-i-1,0),(0,0))) for i in range(len(X))]); lstm=LSTMPolicy(X.shape[1]); loss=lstm.fit(seq,y,epochs=20); lstm.save("results/lstm.pt"); print("LSTM final loss",loss)
