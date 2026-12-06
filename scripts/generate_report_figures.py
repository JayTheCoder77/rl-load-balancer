"""Generate all publication-ready figures and diagrams for the project report."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sdn_rl.config import Config
from sdn_rl.traffic import TrafficGenerator

OUT_DIR = os.path.join(ROOT, "results", "report_figures")


def make_architecture_diagram(out_path: str):
    fig, ax = plt.subplots(figsize=(13, 6.2), facecolor="white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#eef5ff", ec="#2b6cb0"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=2.0,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#1a202c")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=8.3, color="#2d3748")

    def arrow(x0, y0, x1, y1, label="", rad=0.0, color="#2d3748"):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.25,head_length=0.45",
                color=color, lw=1.8,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            ax.text(mx, my + 0.16, label, ha="center", va="bottom",
                    fontsize=8, color=color, fontweight="bold",
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))

    ax.text(5.0, 5.65, "SDN Load-Balancing & Advantage Actor-Critic (A2C) Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#1a365d")

    box(0.3, 3.6, 2.1, 1.35, "1. Traffic Generator",
        "85% Mice (10-50 KB)\n15% Elephants (5-50 MB)\n3x Step Burst (15-30s)",
        fc="#ebf8ff", ec="#3182ce")

    box(3.1, 3.6, 2.1, 1.35, "2. SDN Controller",
        "Selects Server 1..4\n(A2C / ECMP / RR / LC)\n0.5s Control Interval",
        fc="#faf5ff", ec="#805ad5")

    box(6.0, 3.35, 3.6, 1.8, "3. SimPy 4-Server Cluster",
        "Servers 1-4 (60 Mbps, max_conn=4)\nFinite Queue (max_queue_len=16 -> Drop)\nServer 2 Thermal Throttle (t>=20s, 0.35x)",
        fc="#fff5f5", ec="#c53030")

    box(6.0, 0.75, 3.6, 1.55, "4. Network Monitor & Metrics",
        "Mice/Elephant FCT, P95/P99 Latency\nDrop Rate, Throughput, Over-Util >85%\nJain's Fairness Index J in [0.25, 1.0]",
        fc="#f0fff4", ec="#2f855a")

    box(0.5, 0.75, 4.5, 1.55, "5. A2C Agent & Multi-Objective Reward",
        "State (20-dim): [util, queue/16, conn/4, norm_lat, delta_queue] x 4\nActor pi(a|s) -> Server probs   |   Critic V(s) -> Expected Return\ntanh Reward: +Throughput  -Drops  -TailLat  -Imbalance",
        fc="#fffaf0", ec="#dd6b20")

    arrow(2.4, 4.28, 3.1, 4.28, "Flows")
    arrow(5.2, 4.28, 6.0, 4.28, "Route a_t")
    arrow(7.8, 3.35, 7.8, 2.30, "Completions / Drops")
    arrow(6.0, 1.52, 5.0, 1.52, "s_{t+1}, r_t")
    arrow(2.75, 2.30, 3.85, 3.60, "Action a_t ~ pi(a|s)", color="#dd6b20")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_workload_plot(cfg: dict, out_path: str):
    tg = TrafficGenerator(cfg["traffic"], seed=42)
    sizes = [tg.next_flow(i * 0.05, "mixed")[0].size_kb for i in range(1500)]
    mice = [s for s in sizes if s <= 100]
    elephants = [s / 1024.0 for s in sizes if s > 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax1.hist(mice, bins=20, color="#3182ce", alpha=0.85, edgecolor="white")
    ax1.set_title("Mice Requests (85%: 10-50 KB)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Request Size (KB)")
    ax1.set_ylabel("Count")
    ax1.grid(alpha=0.25)

    ax2.hist(elephants, bins=22, color="#dd6b20", alpha=0.85, edgecolor="white")
    ax2.set_title("Elephant Requests (15%: 5-50 MB Pareto)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Request Size (MB)")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.25)

    fig.suptitle("Bimodal Traffic Workload Profile (Mixed / Normal Scenarios)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_stress_timeline(out_path: str):
    t = np.linspace(0, 60, 600)
    arrival_rate = np.where((t >= 15) & (t < 30), 25.0, 8.33)
    srv2_cap = np.where(t >= 20, 21.0, 60.0)

    fig, ax1 = plt.subplots(figsize=(11, 4.2))
    ax1.plot(t, arrival_rate, color="#3182ce", lw=2.5, label="Arrival Rate (req/s)")
    ax1.axvspan(15, 30, color="#fbd38d", alpha=0.35, label="3x Poisson Burst Window (15-30s)")
    ax1.set_xlabel("Simulation Time (s)")
    ax1.set_ylabel("Mean Arrival Rate (req/s)", color="#3182ce")
    ax1.tick_params(axis="y", labelcolor="#3182ce")
    ax1.set_ylim(0, 32)
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(t, srv2_cap, color="#c53030", lw=2.5, ls="--", label="Server 2 Capacity (Mbps)")
    ax2.set_ylabel("Server 2 Processing Speed (Mbps)", color="#c53030")
    ax2.tick_params(axis="y", labelcolor="#c53030")
    ax2.set_ylim(0, 75)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    ax1.set_title("Dynamic Stress Schedule: 3x Step Burst + Server 2 Thermal Throttling", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_learning_curve(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    ep = df.groupby("episode").agg(
        reward=("reward", "sum"),
        loss=("packet_loss", "last"),
        jains=("jains_fairness", "last"),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ax1.plot(ep["episode"], ep["reward"], color="#90cdf4", alpha=0.6, label="Episode Reward")
    ax1.plot(ep["episode"], ep["reward"].rolling(10, min_periods=1).mean(),
             color="#2b6cb0", lw=2.3, label="10-Episode Moving Avg")
    ax1.set_title("A2C Training Convergence (Episode Reward)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(ep["episode"], ep["loss"], color="#feb2b2", alpha=0.7, label="Packet Loss (%)")
    ax2.plot(ep["episode"], ep["loss"].rolling(10, min_periods=1).mean(),
             color="#c53030", lw=2.3, label="10-Episode Moving Avg")
    ax2.set_title("Packet Loss Rate During Training", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Drop Rate (%)")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fct_chart(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    order = ["shortest_path", "random", "round_robin", "ecmp_hash", "least_connections", "least_loaded", "actor_critic"]
    labels = ["Shortest\nPath", "Random", "Round\nRobin", "ECMP\n(mod 4)", "Least\nConn.", "Least\nLoaded", "Actor-Critic\n(Ours)"]
    sub = df[df["scenario"].isin(["mixed", "burst", "dynamic"])]
    g = sub.groupby("algorithm")[["mice_fct_ms", "elephant_fct_ms", "p95_latency"]].mean().reindex(order)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    specs = [
        ("mice_fct_ms", "Mice FCT (ms) — lower is better", "#3182ce"),
        ("elephant_fct_ms", "Elephant FCT (ms) — lower is better", "#dd6b20"),
        ("p95_latency", "Overall P95 Latency (ms) — lower is better", "#805ad5"),
    ]
    for ax, (col, title, col_hex) in zip(axes, specs):
        colors = [col_hex if a != "actor_critic" else "#2f855a" for a in order]
        bars = ax.bar(range(len(order)), g[col].values, color=colors, edgecolor="white")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, g[col].values):
            ax.text(b.get_x() + b.get_width() / 2, v + max(g[col].values) * 0.02, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Flow Completion Time & Tail Latency Across Stress Scenarios (Mixed, Burst, Dynamic)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fairness_chart(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    order = ["shortest_path", "random", "round_robin", "ecmp_hash", "least_connections", "least_loaded", "actor_critic"]
    labels = ["Shortest\nPath", "Random", "Round\nRobin", "ECMP\n(mod 4)", "Least\nConn.", "Least\nLoaded", "Actor-Critic\n(Ours)"]
    sub = df[df["scenario"].isin(["mixed", "burst", "dynamic"])]
    g = sub.groupby("algorithm")[["jains_fairness", "over_util_pct", "packet_loss"]].mean().reindex(order)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    specs = [
        ("jains_fairness", "Jain's Fairness Index (higher = better)", "#2b6cb0"),
        ("over_util_pct", "Over-Utilization >85% (%) (lower = better)", "#c53030"),
        ("packet_loss", "Packet Drop Rate (%) (lower = better)", "#dd6b20"),
    ]
    for ax, (col, title, col_hex) in zip(axes, specs):
        colors = [col_hex if a != "actor_critic" else "#2f855a" for a in order]
        bars = ax.bar(range(len(order)), g[col].values, color=colors, edgecolor="white")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, g[col].values):
            ax.text(b.get_x() + b.get_width() / 2, v + max(max(g[col].values) * 0.02, 0.02), f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Load Fairness, Over-Utilization & Finite-Buffer Drops (Mixed, Burst, Dynamic)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_ablation_chart(csv_path: str, out_path: str):
    df = pd.read_csv(csv_path)
    g = df.groupby("algorithm")[["mice_fct_ms", "elephant_fct_ms", "p95_latency", "packet_loss"]].mean().reindex(["A2C", "DQN"])

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.2))
    specs = [
        ("mice_fct_ms", "Mice FCT (ms)"),
        ("elephant_fct_ms", "Elephant FCT (ms)"),
        ("p95_latency", "P95 Latency (ms)"),
        ("packet_loss", "Packet Drop (%)"),
    ]
    for ax, (col, title) in zip(axes, specs):
        bars = ax.bar(["A2C (Ours)", "DQN"], g[col].values, color=["#2f855a", "#718096"], width=0.55)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, g[col].values):
            ax.text(b.get_x() + b.get_width() / 2, v + max(g[col].values) * 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Algorithmic Ablation: Advantage Actor-Critic (A2C) vs. Value-Based DQN",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = Config.load(os.path.join(ROOT, "configs", "default.json")).raw

    make_architecture_diagram(os.path.join(OUT_DIR, "01_architecture_diagram.png"))
    make_workload_plot(cfg, os.path.join(OUT_DIR, "02_workload_profile.png"))
    make_stress_timeline(os.path.join(OUT_DIR, "03_stress_timeline.png"))

    train_csv = os.path.join(ROOT, "results", "actor_critic_training.csv")
    if os.path.isfile(train_csv):
        make_learning_curve(train_csv, os.path.join(OUT_DIR, "04_a2c_learning_curve.png"))

    eval_csv = os.path.join(ROOT, "results", "policy_evaluation.csv")
    if os.path.isfile(eval_csv):
        make_fct_chart(eval_csv, os.path.join(OUT_DIR, "05_mice_vs_elephant_fct.png"))
        make_fairness_chart(eval_csv, os.path.join(OUT_DIR, "06_fairness_and_overutil.png"))

    ab_csv = os.path.join(ROOT, "results", "dqn_vs_a2c.csv")
    if os.path.isfile(ab_csv):
        make_ablation_chart(ab_csv, os.path.join(OUT_DIR, "07_a2c_vs_dqn_ablation.png"))

    print(f"Generated report figures in: {OUT_DIR}")


if __name__ == "__main__":
    main()
