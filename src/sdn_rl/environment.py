import random
import numpy as np
import simpy
from .topology import DataCenterTopology
from .traffic import TrafficGenerator
from .monitor import NetworkMonitor
from .controller import SDNController, MultiControllerFabric
from .reward import RewardCalculator
from .simulation import PacketNetwork


class LoadBalancingEnv:
    """Event-driven SDN-inspired simulator with a discrete route-selection action."""

    def __init__(self, cfg, seed=42, scenario=None, advanced=True):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)
        self.scenario = scenario or cfg["traffic"].get("scenario", "medium")
        self.advanced = advanced
        self.topology = DataCenterTopology(cfg["network"])
        self.controller = SDNController(self.topology)
        self.fabric = MultiControllerFabric(self.topology, cfg.get("advanced", {}).get("controllers", 2))
        self.monitor = NetworkMonitor()
        self.rewarder = RewardCalculator(cfg["reward"])
        self.state_dim = 15
        self.action_dim = 3

    def reset(self):
        self.env = simpy.Environment()
        self.topology.reset_loads()
        self.controller.reset()
        self.fabric.reset()
        self.monitor.reset()
        self.current_time = 0.0
        self.paths = self.topology.candidate_paths("h0", "h1", self.cfg["simulation"].get("max_paths", 3))
        if not self.paths:
            raise RuntimeError("No candidate route exists between h0 and h1")
        self.default_action = 0
        self.traffic = TrafficGenerator(self.cfg["traffic"], self.seed)
        self.net = PacketNetwork(self.env, self.topology, self.monitor, self.cfg["network"])
        self._next_arrival = 0.0
        # Initial observation interval uses deterministic default route 0.
        self._schedule_until(self.cfg["simulation"].get("step", 1.0))
        return self._state()

    def _schedule_until(self, until):
        while self._next_arrival < until:
            arrival = self._next_arrival
            flow, dt = self.traffic.next_flow(arrival, self.scenario)
            self._next_arrival += max(float(dt), 1e-6)
            if arrival >= until:
                break
            path = self.paths[self.default_action]
            self.monitor.record_offered()
            self.controller.install_route(flow.flow_id, path, arrival)
            self.env.process(self.net.send(flow, path))
        self.env.run(until=float(until))
        self.current_time = float(until)

    def _state_dict(self):
        elapsed = max(self.current_time, 1e-9)
        utils = [self.topology.path_utilization(path, elapsed) for path in self.paths]
        lengths = [len(path) for path in self.paths]
        link_utils = [
            min(1.0, max(0.0, data.get("busy_time", 0.0) / elapsed))
            for _, _, data in self.topology.graph.edges(data=True)
        ]
        metrics = self.monitor.snapshot(elapsed, link_utils)
        return {"path_utilizations": utils, "path_lengths": lengths, **metrics}

    def _state(self):
        data = self._state_dict()
        vals = (
            data["path_utilizations"][:3]
            + [length / 10.0 for length in data["path_lengths"][:3]]
            + [
                data["throughput_mbps"] / 100.0,
                data["latency"] / 100.0,
                data["packet_loss"] / 100.0,
                data["jitter"] / 50.0,
                data["load_imbalance"],
                data["mean_utilization"],
                self._scenario_code(),
                float(self.monitor.sla_violations) / max(self.monitor.completed, 1),
            ]
        )
        return np.asarray((vals + [0.0] * 15)[:self.state_dim], dtype=np.float32)

    def _scenario_code(self):
        return {"low": 0.0, "medium": 0.2, "high": 0.4, "burst": 0.6, "periodic": 0.8, "dynamic": 1.0}.get(self.scenario, 0.2)

    def valid_actions(self):
        return list(range(min(self.action_dim, len(self.paths))))

    def step(self, action):
        if action not in self.valid_actions():
            action = 0
        self.default_action = int(action)
        next_time = self.current_time + self.cfg["simulation"].get("step", 1.0)
        self._schedule_until(next_time)
        metrics = self._state_dict()
        reward = self.rewarder(metrics)
        done = self.current_time >= self.cfg["simulation"].get("duration", 60.0)
        return self._state(), float(reward), bool(done), {**metrics, "action": int(action), "scenario": self.scenario, "time": self.current_time}
