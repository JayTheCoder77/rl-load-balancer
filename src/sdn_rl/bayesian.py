import numpy as np,pandas as pd
class BayesianContext:
    """Optional pgmpy context model for congestion-regime inference."""
    def __init__(self): self.model=None; self.infer=None
    def fit(self,df):
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.estimators import MaximumLikelihoodEstimator
        from pgmpy.inference import VariableElimination
        data=df.copy()
        for c in ["util_bin","loss_bin","lat_bin","regime"]:
            if c not in data: raise ValueError(f"Missing {c}")
        self.model=DiscreteBayesianNetwork([("util_bin","regime"),("loss_bin","regime"),("lat_bin","regime")]); self.model.fit(data[["util_bin","loss_bin","lat_bin","regime"]],estimator=MaximumLikelihoodEstimator); self.infer=VariableElimination(self.model); return self
    def predict_regime(self,util,loss,lat):
        if self.infer is None:return 0
        u=int(np.digitize(util,[.33,.66])); p=int(np.digitize(loss,[1,5])); l=int(np.digitize(lat,[10,50])); q=self.infer.query(["regime"],evidence={"util_bin":u,"loss_bin":p,"lat_bin":l}); return int(np.argmax(q.values))
