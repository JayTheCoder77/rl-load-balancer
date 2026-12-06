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
from sdn_rl.baselines import (
    ShortestPathPolicy,
    RoundRobinPolicy,
    LeastLoadedPolicy,
    LeastConnectionsPolicy,
    RandomPolicy,
    ECMPHashPolicy,
)
from sdn_rl.agent import ActorCriticAgent


def run_episode(cfg, scenario, seed, name, policy, evaluate=True):
    env = LoadBalancingEnv(cfg, seed=seed, scenario=scenario)
    state = env.reset()
    total_reward = 0.0
    actions = Counter()
    last_info = {}
    flow_router = policy.select_flow if isinstance(policy, ECMPHashPolicy) else None
    while True:
        if hasattr(policy, "select_action"):
            action = policy.select_action(state, env.valid_actions(), evaluate=evaluate)
        else:
            action = policy.select(env)
        actions[int(action)] += 1
        state, reward, done, last_info = env.step(action, flow_router=flow_router)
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
    parser.add_argument("--scenarios", nargs="+", default=["normal", "mixed", "burst", "dynamic"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303, 404, 505])
    args = parser.parse_args()

    cfg = Config.load(args.config).raw
    probe_env = LoadBalancingEnv(cfg, seed=cfg.get("seed", 42), scenario=args.scenarios[0])
    agent = ActorCriticAgent(probe_env.state_dim, probe_env.action_dim, cfg["rl"], cfg.get("seed", 42))
    if os.path.isfile(args.model):
        try:
            agent.load(args.model)
            print(f"Loaded actor-critic checkpoint: {args.model}")
        except (ValueError, RuntimeError) as exc:
            print(f"WARNING: {exc} Using fresh weights.")
    else:
        print(f"WARNING: model not found ({args.model}); actor_critic policy is untrained.")

    rows = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            policies = [
                ("shortest_path", ShortestPathPolicy()),
                ("random", RandomPolicy(seed)),
                ("round_robin", RoundRobinPolicy()),
                ("ecmp_hash", ECMPHashPolicy()),
                ("least_connections", LeastConnectionsPolicy()),
                ("least_loaded", LeastLoadedPolicy()),
                ("actor_critic", agent),
            ]
            for name, policy in policies:
                rows.append(run_episode(cfg, scenario, seed, name, policy))
        print(f"Completed scenario: {scenario}")

    frame = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    frame.to_csv(args.output, index=False)
    metrics = [
        "episode_reward", "throughput_mbps", "latency", "p95_latency", "p99_latency",
        "mice_fct_ms", "elephant_fct_ms", "packet_loss", "jains_fairness",
        "over_util_pct", "under_util_pct", "completed", "dropped",
    ]
    summary = frame.groupby(["scenario", "algorithm"])[metrics].agg(["mean", "std"]).round(4)
    summary_path = os.path.splitext(args.output)[0] + "_summary.csv"
    summary.to_csv(summary_path)
    print("\nMean metrics by scenario and algorithm:")
    print(frame.groupby(["scenario", "algorithm"])[metrics].mean().round(3).to_string())
    print(f"\nRaw results: {args.output}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
