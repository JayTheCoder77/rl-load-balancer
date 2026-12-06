"""
compare_baselines.py
====================
Compare the Actor-Critic RL agent against 8 traditional load-balancing
baselines across all traffic scenarios.

Usage
-----
# From the project root:
python scripts/compare_baselines.py

# With a trained model:
python scripts/compare_baselines.py --model results/actor_critic.pt

# Faster smoke-test (1 seed, 2 scenarios):
python scripts/compare_baselines.py --quick

Output
------
results/baseline_comparison.csv       — raw per-episode data
results/baseline_comparison_plot.png  — 6-panel comparison chart
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import (
    ShortestPathPolicy, RoundRobinPolicy, WeightedRoundRobinPolicy,
    LeastLoadedPolicy, LeastConnectionsPolicy, RandomPolicy, ECMPHashPolicy,
    PowerOfTwoChoicesPolicy, AdaptiveThresholdPolicy,
)
from sdn_rl.agent import ActorCriticAgent

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

METRICS = [
    "episode_reward", "throughput_mbps", "latency", "p95_latency", "p99_latency",
    "mice_fct_ms", "elephant_fct_ms", "packet_loss", "jitter", "load_imbalance",
    "jains_fairness", "over_util_pct", "under_util_pct",
    "completed", "dropped", "sla_violations",
]

ALGORITHM_ORDER = [
    "Random", "Shortest Path", "Round Robin",
    "Weighted RR", "ECMP/Hash", "Least Connections", "Least Loaded",
    "Pow-2 Choices", "Adapt. Threshold",
    "Actor-Critic RL",
]

# Colour palette: traditional=blue family, RL=vivid orange
PALETTE = {
    "Random":             "#8ecae6",
    "Shortest Path":      "#219ebc",
    "Round Robin":        "#023047",
    "Weighted RR":        "#457b9d",
    "ECMP/Hash":          "#1d3557",
    "Least Connections":  "#21867a",
    "Least Loaded":       "#2a9d8f",
    "Pow-2 Choices":      "#52b788",
    "Adapt. Threshold":   "#74c69d",
    "Actor-Critic RL":    "#f77f00",
}


def make_policies(seed: int, model_path: str):
    """Instantiate all policies. Returns list of (display_name, policy, is_rl)."""
    cfg = Config.load(os.path.join(ROOT, "configs", "default.json")).raw
    probe = LoadBalancingEnv(cfg, seed=seed, scenario="mixed")
    agent = ActorCriticAgent(probe.state_dim, probe.action_dim, cfg["rl"], seed)
    if model_path and os.path.isfile(model_path):
        try:
            agent.load(model_path)
            print(f"  ✓ Loaded checkpoint: {model_path}")
        except (ValueError, RuntimeError) as exc:
            print(f"  ⚠ {exc} — Actor-Critic uses fresh weights")
    else:
        print(f"  ⚠ No checkpoint found – Actor-Critic uses random weights")

    return [
        ("Random",             RandomPolicy(seed),                False),
        ("Shortest Path",      ShortestPathPolicy(),              False),
        ("Round Robin",        RoundRobinPolicy(),                False),
        ("Weighted RR",        WeightedRoundRobinPolicy(),        False),
        ("ECMP/Hash",          ECMPHashPolicy(),                  False),
        ("Least Connections",  LeastConnectionsPolicy(),          False),
        ("Least Loaded",       LeastLoadedPolicy(),               False),
        ("Pow-2 Choices",      PowerOfTwoChoicesPolicy(seed),     False),
        ("Adapt. Threshold",   AdaptiveThresholdPolicy(0.70),     False),
        ("Actor-Critic RL",    agent,                             True),
    ]


def run_episode(cfg, scenario: str, seed: int, name: str, policy, is_rl: bool) -> dict:
    env = LoadBalancingEnv(cfg, seed=seed, scenario=scenario)
    state = env.reset()
    total_reward = 0.0
    actions = Counter()
    last_info: dict = {}
    flow_router = policy.select_flow if isinstance(policy, ECMPHashPolicy) else None
    while True:
        action = (
            policy.select_action(state, env.valid_actions(), evaluate=True)
            if is_rl else policy.select(env)
        )
        actions[int(action)] += 1
        state, reward, done, last_info = env.step(action, flow_router=flow_router)
        total_reward += reward
        if done:
            break
    return {
        **last_info,
        "algorithm":      name,
        "seed":           seed,
        "scenario":       scenario,
        "episode_reward": total_reward,
        "steps":          sum(actions.values()),
        "action_dist":    str(dict(sorted(actions.items()))),
    }


def run_all(cfg, scenarios, seeds, model_path) -> pd.DataFrame:
    rows = []
    total = len(scenarios) * len(seeds)
    done_count = 0
    for scenario in scenarios:
        for seed in seeds:
            done_count += 1
            print(f"\n[{done_count}/{total}] scenario={scenario}, seed={seed}")
            policies = make_policies(seed, model_path)
            for name, policy, is_rl in policies:
                try:
                    row = run_episode(cfg, scenario, seed, name, policy, is_rl)
                    rows.append(row)
                    print(f"    {name:<22} reward={row['episode_reward']:+.3f}  "
                          f"tput={row['throughput_mbps']:.1f} Mbps  "
                          f"loss={row['packet_loss']:.2f}%  "
                          f"lat={row['latency']:.1f} ms")
                except Exception as exc:
                    print(f"    {name:<22} ERROR: {exc}")
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Visualisation
# ──────────────────────────────────────────────────────────────────────────────

def plot_comparison(df: pd.DataFrame, out_path: str):
    """Six-panel comparison chart."""
    sns.set_theme(style="darkgrid", font_scale=0.85)

    panel_cfg = [
        ("episode_reward",   "Episode Reward (↑ better)",   "higher = better"),
        ("throughput_mbps",  "Throughput (Mbps) (↑)",       "higher = better"),
        ("latency",          "Latency (ms) (↓ better)",     "lower = better"),
        ("packet_loss",      "Packet Loss (%) (↓)",         "lower = better"),
        ("load_imbalance",   "Load Imbalance (↓)",          "lower = better"),
        ("sla_violations",   "SLA Violations (↓)",          "lower = better"),
    ]

    # Algorithms that appear in data, in desired order
    algos_in = [a for a in ALGORITHM_ORDER if a in df["algorithm"].unique()]
    colours = [PALETTE.get(a, "#999999") for a in algos_in]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        "SDN Load-Balancing: RL Agent vs Traditional Baselines\n"
        f"({df['scenario'].nunique()} traffic scenarios × {df['seed'].nunique()} seeds)",
        fontsize=14, fontweight="bold", y=0.98,
    )

    for ax, (metric, ylabel, hint) in zip(axes.flat, panel_cfg):
        sub = df[df["algorithm"].isin(algos_in)].copy()
        order_map = {a: i for i, a in enumerate(algos_in)}
        sub["_order"] = sub["algorithm"].map(order_map)
        sub = sub.sort_values("_order")

        means = sub.groupby("algorithm")[metric].mean().reindex(algos_in)
        stds  = sub.groupby("algorithm")[metric].std().reindex(algos_in).fillna(0)

        bars = ax.bar(
            range(len(algos_in)), means.values,
            yerr=stds.values, capsize=3,
            color=colours, edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="#aaaaaa", elinewidth=0.8),
        )
        # Highlight RL bar
        rl_idx = algos_in.index("Actor-Critic RL") if "Actor-Critic RL" in algos_in else -1
        if rl_idx >= 0:
            bars[rl_idx].set_edgecolor("#f77f00")
            bars[rl_idx].set_linewidth(2.5)

        ax.set_xticks(range(len(algos_in)))
        ax.set_xticklabels(algos_in, rotation=35, ha="right", fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(hint, fontsize=8, color="#666666", pad=3)

        # Annotate bars
        for i, (m, s) in enumerate(zip(means.values, stds.values)):
            if not np.isnan(m):
                ax.text(i, m + s + abs(m) * 0.02, f"{m:.2f}",
                        ha="center", va="bottom", fontsize=6.5,
                        color=PALETTE.get(algos_in[i], "#333"))

    # Legend patch
    rl_patch = mpatches.Patch(color=PALETTE["Actor-Critic RL"], label="Actor-Critic RL (our model)")
    base_patch = mpatches.Patch(color="#219ebc", label="Traditional baselines")
    fig.legend(handles=[rl_patch, base_patch], loc="lower center",
               ncol=2, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.01))

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n✓ Plot saved → {out_path}")


def plot_per_scenario(df: pd.DataFrame, out_path: str):
    """Heatmap: mean reward per (scenario, algorithm)."""
    algos_in = [a for a in ALGORITHM_ORDER if a in df["algorithm"].unique()]
    pivot = (
        df.groupby(["scenario", "algorithm"])["episode_reward"]
          .mean()
          .unstack("algorithm")
          .reindex(columns=algos_in)
    )
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        pivot, ax=ax, cmap="RdYlGn", annot=True, fmt=".2f",
        linewidths=0.5, linecolor="#cccccc",
        cbar_kws={"label": "Mean Episode Reward"},
    )
    ax.set_title("Mean Episode Reward — Scenario × Algorithm Heatmap", fontsize=12, pad=10)
    ax.set_xlabel("Algorithm", labelpad=8)
    ax.set_ylabel("Traffic Scenario", labelpad=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"✓ Heatmap saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare RL vs baselines.")
    parser.add_argument("--config",  default=os.path.join(ROOT, "configs", "default.json"))
    parser.add_argument("--model",   default=os.path.join(ROOT, "results", "actor_critic.pt"))
    parser.add_argument("--output",  default=os.path.join(ROOT, "results", "baseline_comparison.csv"))
    parser.add_argument("--seeds",   nargs="+", type=int, default=[101, 202, 303])
    parser.add_argument("--scenarios", nargs="+",
                        default=["low", "normal", "medium", "high", "mixed", "burst", "periodic", "dynamic"])
    parser.add_argument("--quick",   action="store_true",
                        help="Quick smoke-test: 1 seed, 2 scenarios")
    args = parser.parse_args()

    if args.quick:
        args.seeds     = [42]
        args.scenarios = ["medium", "high"]

    cfg = Config.load(args.config).raw

    print("=" * 60)
    print("  SDN Load-Balancing Baseline Comparison")
    print(f"  Scenarios : {args.scenarios}")
    print(f"  Seeds     : {args.seeds}")
    print(f"  Model     : {args.model}")
    print("=" * 60)

    df = run_all(cfg, args.scenarios, args.seeds, args.model)

    # ── Save CSV ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\n✓ Raw data → {args.output}")

    # ── Print summary table ─────────────────────────────────────────────────
    summary_cols = ["episode_reward", "throughput_mbps", "latency", "packet_loss",
                    "load_imbalance", "sla_violations"]
    algos_in = [a for a in ALGORITHM_ORDER if a in df["algorithm"].unique()]
    summary = (
        df.groupby("algorithm")[summary_cols]
          .agg(["mean", "std"])
          .reindex(algos_in)
    )
    print("\n" + "=" * 60)
    print("  SUMMARY  (mean ± std across seeds & scenarios)")
    print("=" * 60)
    means = df.groupby("algorithm")[summary_cols].mean().reindex(algos_in)
    stds  = df.groupby("algorithm")[summary_cols].std().reindex(algos_in)
    for algo in algos_in:
        tag = " ← OUR MODEL" if algo == "Actor-Critic RL" else ""
        print(f"\n  {algo}{tag}")
        for col in summary_cols:
            m = means.loc[algo, col]
            s = stds.loc[algo, col]
            print(f"    {col:<20} {m:>8.3f} ± {s:.3f}")

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_base = os.path.splitext(args.output)[0]
    plot_comparison(df, plot_base + "_plot.png")
    plot_per_scenario(df, plot_base + "_heatmap.png")

    # ── Rank table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RANKING by mean episode reward (best first)")
    print("=" * 60)
    rank = (
        df.groupby("algorithm")["episode_reward"]
          .mean()
          .sort_values(ascending=False)
          .reset_index()
    )
    rank.columns = ["Algorithm", "Mean Reward"]
    rank["Rank"] = range(1, len(rank) + 1)
    print(rank[["Rank", "Algorithm", "Mean Reward"]].to_string(index=False))


if __name__ == "__main__":
    main()
