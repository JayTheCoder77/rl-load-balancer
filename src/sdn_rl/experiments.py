import numpy as np
from .baselines import ECMPHashPolicy


def run_policy(env, policy, episodes=1, algorithm="baseline"):
    rows = []
    flow_router = policy.select_flow if isinstance(policy, ECMPHashPolicy) else None
    for ep in range(episodes):
        s = env.reset()
        total = 0.0
        while True:
            if hasattr(policy, "select_action"):
                a = policy.select_action(s, env.valid_actions(), evaluate=True)
            else:
                a = policy.select(env)
            ns, r, d, info = env.step(a, flow_router=flow_router)
            total += r
            rows.append({**info, "episode": ep, "algorithm": algorithm, "total_reward": total})
            s = ns
            if d:
                break
    return rows


def collect_supervised_dataset(cfg, seeds=(1, 2, 3), scenario="medium", steps=50):
    X = []
    y = []
    for seed in seeds:
        env = None
        from .environment import LoadBalancingEnv
        env = LoadBalancingEnv(cfg, seed=seed, scenario=scenario)
        s = env.reset()
        for _ in range(steps):
            loads = env.server_loads()
            a = int(np.argmin(loads))
            X.append(s.copy())
            y.append(a)
            s, _, d, _ = env.step(a)
            if d:
                break
    return np.asarray(X), np.asarray(y)
