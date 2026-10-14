"""Evaluate baseline and actor-critic policies on common held-out seeds."""
import argparse
import os
import sys
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.baselines import ShortestPathPolicy, RoundRobinPolicy, LeastLoadedPolicy, RandomPolicy
from sdn_rl.agent import ActorCriticAgent


def run_episode(cfg, scenario, seed, name, policy, evaluate=True):
    env = LoadBalancingEnv(cfg, seed=seed, scenario=scenario)
    state = env.reset()
    total_reward = 0.0
    actions = Counter()
    last_info = {}
    while True:
        if name == "actor_critic":
            action = policy.select_action(state, env.valid_actions(), evaluate=evaluate)
        else:
            action = policy.select(env)
        actions[int(action)] += 1
        state, reward, done, last_info = env.step(action)
        total_reward += reward
        if done:
            break
    return {
        **last_info,
        "algorithm": name,
        "seed": seed,
        "scenario": scenario,
        "episode_reward": total_reward,
        "control_steps": sum(actions.values()),
        "action_counts": str(dict(sorted(actions.items()))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "default.json"))
    parser.add_argument("--model", default=os.path.join(ROOT, "results", "actor_critic.pt"))
    parser.add_argument("--output", default=os.path.join(ROOT, "results", "policy_evaluation.csv"))
    parser.add_argument("--scenarios", nargs="+", default=["low", "medium", "high"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    args = parser.parse_args()

    cfg = Config.load(args.config).raw
    agent = ActorCriticAgent(15, 3, cfg["rl"], cfg.get("seed", 42))
    if os.path.isfile(args.model):
        agent.load(args.model)
        print(f"Loaded actor-critic checkpoint: {args.model}")
    else:
        print(f"WARNING: model not found ({args.model}); actor_critic policy is untrained.")

    rows = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            policies = [
                ("shortest_path", ShortestPathPolicy()),
                ("random", RandomPolicy(seed)),
                ("round_robin", RoundRobinPolicy()),
                ("least_loaded", LeastLoadedPolicy()),
                ("actor_critic", agent),
            ]
            for name, policy in policies:
                rows.append(run_episode(cfg, scenario, seed, name, policy))
        print(f"Completed scenario: {scenario}")

    frame = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    frame.to_csv(args.output, index=False)
    metrics = ["episode_reward", "throughput_mbps", "latency", "packet_loss", "jitter", "load_imbalance", "completed", "dropped"]
    summary = frame.groupby(["scenario", "algorithm"])[metrics].agg(["mean", "std"]).round(4)
    summary_path = os.path.splitext(args.output)[0] + "_summary.csv"
    summary.to_csv(summary_path)
    print("\nMean metrics by scenario and algorithm:")
    print(frame.groupby(["scenario", "algorithm"])[metrics].mean().round(4).to_string())
    print(f"\nRaw results: {args.output}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
