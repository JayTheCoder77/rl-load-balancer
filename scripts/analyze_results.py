import sys,os
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","src"))
import pandas as pd
from sdn_rl.statistics import anova_by_algorithm,paired_algorithm_test,make_minitab_wide
from sdn_rl.plotting import make_plots
from sdn_rl.metrics import aggregate

df=pd.read_csv("results/full_experiments.csv"); os.makedirs("results/statistics",exist_ok=True); aggregate(df).to_csv("results/statistics/aggregate.csv",index=False)
for metric in ["throughput_mbps","latency","packet_loss","jitter","load_imbalance"]: print(metric,"ANOVA",anova_by_algorithm(df,metric),"paired",paired_algorithm_test(df,metric))
make_minitab_wide(df,"results/minitab"); make_plots(df,"results/plots"); print("Analysis complete.")
