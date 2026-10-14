import numpy as np,pandas as pd
from scipy import stats

def save_records(records,path): pd.DataFrame(records).to_csv(path,index=False)
def aggregate(df,group=["algorithm"]): return df.groupby(group)[["throughput_mbps","latency","packet_loss","jitter","load_imbalance","sla_violations"]].agg(["mean","std","count"]).reset_index()
def ci95(x):
    x=np.asarray(x,dtype=float); x=x[~np.isnan(x)];
    if len(x)<2:return (float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan)
    m=x.mean(); se=stats.sem(x); h=stats.t.ppf(.975,len(x)-1)*se; return float(m),float(m-h),float(m+h)
def effect_vs_baseline(df,metric,baseline="shortest_path",candidate="actor_critic"):
    a=df[df.algorithm==baseline][metric].mean(); b=df[df.algorithm==candidate][metric].mean(); return float((b-a)/abs(a)*100) if a else np.nan
