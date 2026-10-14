from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def make_plots(df,outdir="results/plots"):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    metrics=[("throughput_mbps","Throughput (Mbps)"),("latency","Latency (ms)"),("packet_loss","Packet Loss (%)"),("jitter","Jitter (ms)"),("load_imbalance","Load Imbalance"),("sla_violations","SLA Violations")]
    for col,label in metrics:
        plt.figure(figsize=(10,6)); df.groupby("algorithm")[col].mean().sort_values().plot(kind="bar"); plt.ylabel(label); plt.title(f"{label} by Algorithm"); plt.xticks(rotation=30,ha="right"); plt.tight_layout(); plt.savefig(out/f"{col}.png",dpi=180); plt.close()
    if "episode" in df:
        plt.figure(figsize=(10,6)); x=df.groupby("episode")["total_reward"].mean(); x.plot(); plt.xlabel("Episode"); plt.ylabel("Reward"); plt.title("Learning Curve"); plt.tight_layout(); plt.savefig(out/"learning_curve.png",dpi=180); plt.close()
