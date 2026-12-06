import sys
from pathlib import Path

import numpy as np
import simpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdn_rl.config import Config
from sdn_rl.environment import LoadBalancingEnv
from sdn_rl.topology import DataCenterTopology
from sdn_rl.simulation import PacketNetwork, SimServer
from sdn_rl.monitor import NetworkMonitor, jains_fairness_index
from sdn_rl.traffic import TrafficGenerator
from sdn_rl.baselines import ECMPHashPolicy, LeastConnectionsPolicy
from sdn_rl.agent import ActorCriticAgent
from sdn_rl.dqn import DQNAgent
from sdn_rl.visualization import LiveTelemetryEngine


def load_cfg():
    return Config.load(str(ROOT / "configs" / "default.json")).raw


def test_env_reset_step_shapes_and_metrics():
    cfg = load_cfg()
    env = LoadBalancingEnv(cfg, seed=1, scenario="mixed")
    state = env.reset()
    assert state.shape == (20,)
    assert env.valid_actions() == [0, 1, 2, 3]
    next_state, reward, done, info = env.step(0)
    assert next_state.shape == (20,)
    assert np.isfinite(reward)
    assert "throughput_mbps" in info
    assert "jains_fairness" in info
    assert "mice_fct_ms" in info
    assert "elephant_fct_ms" in info
    assert "p95_latency" in info
    assert "p99_latency" in info
    assert "over_util_pct" in info
    assert "under_util_pct" in info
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


def test_bimodal_mice_and_elephant_traffic():
    cfg = load_cfg()
    for sc in ("mixed", "normal"):
        tg = TrafficGenerator(cfg["traffic"], seed=7)
        flows = [tg.next_flow(i * 0.1, sc)[0] for i in range(400)]
        mice = [f for f in flows if f.flow_class == "mice"]
        elephants = [f for f in flows if f.flow_class == "elephant"]
        mice_ratio = len(mice) / len(flows)
        assert 0.78 <= mice_ratio <= 0.92
        assert all(10.0 <= f.size_kb <= 50.0 for f in mice)
        assert all(5120.0 <= f.size_kb <= 51200.0 for f in elephants)


def test_step_burst_and_thermal_degradation():
    cfg = load_cfg()
    tg = TrafficGenerator(cfg["traffic"], seed=3)
    assert not tg.is_burst_active(10.0, "burst")
    assert tg.is_burst_active(20.0, "burst")
    assert not tg.is_burst_active(31.0, "burst")

    env = LoadBalancingEnv(cfg, seed=3, scenario="dynamic")
    env.reset()
    srv2 = env.servers[1]
    nominal_rate = srv2.effective_capacity_mbps(10.0)
    degraded_rate = srv2.effective_capacity_mbps(25.0)
    assert degraded_rate < nominal_rate


def test_finite_server_queue_drops_under_overload():
    env = simpy.Environment()
    monitor = NetworkMonitor()
    srv = SimServer(env, 0, capacity_mbps=10.0, max_queue_len=2, max_conn=1, request_timeout_s=5.0, monitor=monitor)

    class BigFlow:
        flow_id = 1
        size_kb = 10240.0
        flow_class = "elephant"

    for idx in range(6):
        f = BigFlow()
        f.flow_id = idx
        env.process(srv.handle(f, propagation_s=0.0))
    env.run()
    assert srv.dropped >= 3
    assert monitor.dropped == srv.dropped


def test_jains_fairness_and_ecmp_modulo_4():
    assert abs(jains_fairness_index([0.5, 0.5, 0.5, 0.5]) - 1.0) < 1e-9
    assert abs(jains_fairness_index([1.0, 0.0, 0.0, 0.0]) - 0.25) < 1e-9
    ecmp = ECMPHashPolicy()
    chosen = {ecmp.select_flow({"flow_id": i}, n_servers=4) for i in range(50)}
    assert chosen == {0, 1, 2, 3}
    # Same input is deterministic
    assert ecmp.select_flow(42, 4) == ecmp.select_flow(42, 4)


def test_a2c_inspect_dqn_and_telemetry_engine():
    cfg = load_cfg()
    env = LoadBalancingEnv(cfg, seed=11, scenario="mixed")
    s = env.reset()
    a2c = ActorCriticAgent(env.state_dim, env.action_dim, cfg["rl"], seed=11)
    action, probs, v_s = a2c.inspect(s, env.valid_actions())
    assert action in env.valid_actions()
    assert probs.shape == (4,)
    assert abs(float(np.sum(probs)) - 1.0) < 1e-5
    assert np.isfinite(v_s)

    dqn = DQNAgent(env.state_dim, env.action_dim, cfg["rl"], seed=11)
    for _ in range(10):
        a = dqn.select_action(s, env.valid_actions())
        ns, r, d, _ = env.step(a)
        dqn.remember(s, a, r, ns, d)
        s = ns
    res = dqn.update(4)
    assert res is not None and np.isfinite(res["dqn_loss"])

    engine = LiveTelemetryEngine(cfg, policy_name="Actor-Critic RL", scenario="mixed", duration=10.0)
    info = engine.step_once()
    assert 0.25 <= info["jains_fairness"] <= 1.0
    assert np.isfinite(engine.last_value)
    assert abs(float(np.sum(engine.last_probs)) - 1.0) < 1e-5
