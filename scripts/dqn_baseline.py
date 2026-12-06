"""Lightweight DQN vs. A2C ablation benchmark (DRL-R & AQROM)."""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.agent import ActorCriticAgent
from sdn_rl.dqn import DQNAgent


def train_and_eval(cfg, episodes=40, eval_seeds=(101, 202, 303), scenarios=("mixed", "burst", "dynamic")):
    probe = LoadBalancingEnv(cfg, seed=cfg["seed"], scenario="mixed")
    rcfg = cfg["rl"]
    a2c = ActorCriticAgent(probe.state_dim, probe.action_dim, rcfg, cfg["seed"])
    dqn = DQNAgent(probe.state_dim, probe.action_dim, rcfg, cfg["seed"])

    train_rows = []
    for ep in range(episodes):
        sc = scenarios[ep % len(scenarios)]
        for name, agent in (("A2C", a2c), ("DQN", dqn)):
            env = LoadBalancingEnv(cfg, seed=cfg["seed"] + ep, scenario=sc)
            s = env.reset()
            total = 0.0
            while True:
                a = agent.select_action(s, env.valid_actions(), evaluate=False)
                ns, r, d, info = env.step(a)
                agent.remember(s, a, r, ns, d)
                agent.update(rcfg["batch_size"])
                total += r
                s = ns
                if d:
                    break
            train_rows.append({
                "episode": ep,
                "algorithm": name,
                "scenario": sc,
                "episode_reward": total,
                "jains_fairness": info["jains_fairness"],
                "packet_loss": info["packet_loss"],
            })

    eval_rows = []
    for sc in scenarios:
        for seed in eval_seeds:
            for name, agent in (("A2C", a2c), ("DQN", dqn)):
                env = LoadBalancingEnv(cfg, seed=seed, scenario=sc)
                s = env.reset()
                total = 0.0
                step_rewards = []
                while True:
                    a = agent.select_action(s, env.valid_actions(), evaluate=True)
                    s, r, d, info = env.step(a)
                    total += r
                    step_rewards.append(r)
                    if d:
                        break
                eval_rows.append({
                    "algorithm": name,
                    "scenario": sc,
                    "seed": seed,
                    "episode_reward": total,
                    "reward_std": float(np.std(step_rewards)),
                    "throughput_mbps": info["throughput_mbps"],
                    "latency": info["latency"],
                    "p95_latency": info["p95_latency"],
                    "p99_latency": info["p99_latency"],
                    "mice_fct_ms": info["mice_fct_ms"],
                    "elephant_fct_ms": info["elephant_fct_ms"],
                    "packet_loss": info["packet_loss"],
                    "jains_fairness": info["jains_fairness"],
                    "over_util_pct": info["over_util_pct"],
                    "under_util_pct": info["under_util_pct"],
                })
    return a2c, dqn, pd.DataFrame(train_rows), pd.DataFrame(eval_rows)


def main():
    parser = argparse.ArgumentParser(description="A2C vs DQN lightweight ablation")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "default.json"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--output", default=os.path.join(ROOT, "results", "dqn_vs_a2c.csv"))
    args = parser.parse_args()

    cfg = Config.load(args.config).raw
    _, dqn, _, eval_df = train_and_eval(cfg, episodes=args.episodes)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    eval_df.to_csv(args.output, index=False)
    dqn.save(os.path.join(ROOT, "results", "dqn.pt"))

    cols = [
        "episode_reward", "reward_std", "mice_fct_ms", "elephant_fct_ms",
        "p95_latency", "packet_loss", "jains_fairness", "over_util_pct",
    ]
    print("\nA2C vs DQN Ablation Summary (mean):")
    print(eval_df.groupby("algorithm")[cols].mean().round(3).to_string())
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
