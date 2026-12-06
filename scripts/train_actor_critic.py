import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.agent import ActorCriticAgent

cfg = Config.load().raw
rcfg = cfg["rl"]
probe_env = LoadBalancingEnv(cfg, seed=cfg["seed"], scenario="mixed")
agent = ActorCriticAgent(probe_env.state_dim, probe_env.action_dim, rcfg, cfg["seed"])

train_scenarios = ["mixed", "dynamic", "burst", "normal"]
rows = []
for ep in range(cfg["simulation"]["episodes"]):
    scenario = train_scenarios[ep % len(train_scenarios)]
    env = LoadBalancingEnv(cfg, seed=cfg["seed"] + ep, scenario=scenario)
    s = env.reset()
    total = 0.0
    while True:
        a = agent.select_action(s, env.valid_actions())
        ns, r, d, info = env.step(a)
        agent.remember(s, a, r, ns, d)
        agent.update(rcfg["batch_size"])
        total += r
        rows.append({
            "episode": ep,
            "step": len(rows),
            "reward": r,
            "total_reward": total,
            "scenario": scenario,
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
        s = ns
        if d:
            break
    if (ep + 1) % 10 == 0:
        print(
            f"Episode {ep+1} ({scenario}): reward={total:.3f} "
            f"J={info['jains_fairness']:.3f} loss={info['packet_loss']:.2f}% "
            f"mice={info['mice_fct_ms']:.1f}ms el={info['elephant_fct_ms']:.1f}ms"
        )

os.makedirs("results", exist_ok=True)
agent.save("results/actor_critic.pt")
pd.DataFrame(rows).to_csv("results/actor_critic_training.csv", index=False)
print("saved results/actor_critic.pt")
