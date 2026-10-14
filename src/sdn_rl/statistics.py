import pandas as pd,numpy as np
from scipy.stats import f_oneway,ttest_rel

def anova_by_algorithm(df,metric):
    groups=[g[metric].dropna().values for _,g in df.groupby("algorithm") if len(g)]
    if len(groups)<2:return {"F":np.nan,"p":np.nan}
    F,p=f_oneway(*groups); return {"F":float(F),"p":float(p)}
def paired_algorithm_test(df,metric,a="actor_critic",b="least_loaded"):
    piv=df.pivot_table(index=["scenario","seed"],columns="algorithm",values=metric,aggfunc="mean").dropna(subset=[a,b])
    if len(piv)<2:return {"t":np.nan,"p":np.nan,"n":len(piv)}
    t,p=ttest_rel(piv[a],piv[b]); return {"t":float(t),"p":float(p),"n":int(len(piv))}
def make_minitab_wide(df,outdir):
    import os; os.makedirs(outdir,exist_ok=True)
    for metric in ["throughput_mbps","latency","packet_loss","jitter","load_imbalance"]:
        wide=df.pivot_table(index=["scenario","seed"],columns="algorithm",values=metric,aggfunc="mean").reset_index(); wide.to_csv(os.path.join(outdir,f"minitab_{metric}.csv"),index=False)
