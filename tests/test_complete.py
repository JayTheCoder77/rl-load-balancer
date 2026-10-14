import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.topology import DataCenterTopology
from sdn_rl.simulation import PacketNetwork
from sdn_rl.monitor import NetworkMonitor
import simpy


def load_cfg():
    return Config.load(str(ROOT / "configs" / "default.json")).raw


def test_env_reset_step_shapes_and_metrics():
    cfg = load_cfg()
    env = LoadBalancingEnv(cfg, seed=1, scenario="burst")
    state = env.reset()
    assert state.shape == (15,)
    next_state, reward, done, info = env.step(0)
    assert next_state.shape == (15,)
    assert np.isfinite(reward)
    assert "throughput_mbps" in info
    assert info["offered"] >= info["completed"]


def test_configured_link_capacities_reach_simulator():
    cfg = load_cfg()
    env = LoadBalancingEnv(cfg, seed=42, scenario="high")
    env.reset()
    expected = [
        [60.0, 60.0, 60.0],
        [100.0, 100.0, 100.0],
        [100.0, 40.0, 60.0],
    ]
    actual = [
        [env.net.links[(u, v)].capacity for u, v in zip(path[:-1], path[1:])]
        for path in env.paths
    ]
    assert actual == expected


def test_candidate_routes_are_distinct():
    cfg = load_cfg()
    topology = DataCenterTopology(cfg["network"])
    paths = topology.candidate_paths("h0", "h1", 3)
    assert len(paths) == 3
    assert len({tuple(path) for path in paths}) == 3


def test_simulator_latency_differs_by_configured_route():
    cfg = load_cfg()
    observations = []
    for path_index in range(3):
        topology = DataCenterTopology(cfg["network"])
        paths = topology.candidate_paths("h0", "h1", 3)
        env = simpy.Environment()
        monitor = NetworkMonitor()
        net = PacketNetwork(env, topology, monitor, cfg["network"])

        class Flow:
            flow_id = 1
            size_kb = 64.0

        env.process(net.send(Flow(), paths[path_index]))
        env.run()
        observations.append(monitor.delays[0])
    assert observations[1] < observations[0] < observations[2]


def test_invalid_action_falls_back_safely():
    env = LoadBalancingEnv(load_cfg(), seed=2, scenario="low")
    env.reset()
    _, _, _, info = env.step(99)
    assert info["action"] == 0
