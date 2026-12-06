import random
import numpy as np
import simpy
from .topology import DataCenterTopology
from .traffic import TrafficGenerator
from .monitor import NetworkMonitor
from .controller import SDNController, MultiControllerFabric
from .reward import RewardCalculator
from .simulation import PacketNetwork, ServerCluster


class LoadBalancingEnv:
    """Event-driven SimPy SDN load-balancing environment across 4 servers."""

    def __init__(self, cfg, seed=42, scenario=None, advanced=True):
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)
        self.scenario = scenario or cfg["traffic"].get("scenario", "mixed")
        self.advanced = advanced
        self.topology = DataCenterTopology(cfg["network"])
        self.controller = SDNController(self.topology)
        self.fabric = MultiControllerFabric(self.topology, cfg.get("advanced", {}).get("controllers", 2))
        self.monitor = NetworkMonitor()
        self.rewarder = RewardCalculator(cfg["reward"])

        self.n_servers = int(cfg["network"].get("servers", 4))
        self.features_per_server = 5
        self.state_dim = self.n_servers * self.features_per_server
        self.action_dim = self.n_servers
        self.observation_shape = (self.state_dim,)
        self.action_space_n = self.action_dim

        self._last_utils = [0.0] * self.n_servers
        self._last_queues = [0] * self.n_servers
        self._last_conns = [0] * self.n_servers
        self._last_lats = [0.0] * self.n_servers
        self._prev_queues = [0.0] * self.n_servers
        self._last_delta_queues = [0.0] * self.n_servers
        self._step_flows = []
        self._last_metrics = {}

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
        self.server_paths = [
            self.topology.candidate_paths("h0", f"srv{i}", 1)[0]
            for i in range(self.n_servers)
        ]

        self.default_action = 0
        self.traffic = TrafficGenerator(self.cfg["traffic"], self.seed)
        self.net = PacketNetwork(self.env, self.topology, self.monitor, self.cfg["network"])
        thermal_enabled = bool(self.cfg["network"].get("thermal_degradation", True)) and (
            self.scenario in ("dynamic", "burst", "mixed")
        )
        self.servers = ServerCluster(self.env, self.monitor, self.cfg["network"], thermal_enabled=thermal_enabled)

        self._last_utils = [0.0] * self.n_servers
        self._last_queues = [0] * self.n_servers
        self._last_conns = [0] * self.n_servers
        self._last_lats = [0.0] * self.n_servers
        self._prev_queues = [0.0] * self.n_servers
        self._last_delta_queues = [0.0] * self.n_servers
        self._step_flows = []
        self._next_arrival = 0.0

        step_dt = float(self.cfg["simulation"].get("step", 0.5))
        self._schedule_until(step_dt)
        return self._state()

    def _schedule_until(self, until, flow_router=None):
        until = float(until)
        step_dt = max(until - self.current_time, 1e-9)
        self.monitor.begin_step()
        self._step_flows = []

        while self._next_arrival < until:
            arrival = self._next_arrival
            flow, dt = self.traffic.next_flow(arrival, self.scenario)
            self._next_arrival += max(float(dt), 1e-6)
            if arrival >= until:
                break
            target_srv = (
                int(flow_router(flow, self)) % self.n_servers
                if flow_router is not None
                else self.default_action
            )
            path = self.server_paths[target_srv]
            self.monitor.record_offered(flow.flow_class)
            self.controller.install_route(flow.flow_id, path, arrival)
            prop_s = 0.001 * max(len(path) - 1, 1)
            self.env.process(self.servers.dispatch(target_srv, flow, propagation_s=prop_s))
            self._step_flows.append((flow, target_srv))

        self.env.run(until=until)
        self.current_time = until

        max_queue = max(float(self.cfg["network"].get("max_queue_len", 16)), 1.0)
        utils, queues, conns, lats, deltas = [], [], [], [], []
        for idx, srv in enumerate(self.servers.servers):
            u, q, c, lat = srv.sample_step(until, step_dt)
            dq = float(np.clip((q - self._prev_queues[idx]) / max_queue, -1.0, 1.0))
            utils.append(u)
            queues.append(q)
            conns.append(c)
            lats.append(lat)
            deltas.append(dq)
            self._prev_queues[idx] = float(q)

        self._last_utils = utils
        self._last_queues = queues
        self._last_conns = conns
        self._last_lats = lats
        self._last_delta_queues = deltas
        self._last_metrics = self.monitor.snapshot(
            self.current_time,
            self._last_utils,
            queues=self._last_queues,
            max_queue_len=max_queue,
            record_step=True,
        )

    def _state_dict(self):
        return {
            "server_utils": list(self._last_utils),
            "server_queues": list(self._last_queues),
            "server_conns": list(self._last_conns),
            "server_lats": list(self._last_lats),
            "delta_queues": list(self._last_delta_queues),
            "path_utilizations": list(self._last_utils[:3]),
            **self._last_metrics,
        }

    def _state(self):
        max_queue = max(float(self.cfg["network"].get("max_queue_len", 16)), 1.0)
        max_conn = max(float(self.cfg["network"].get("max_conn", 4)), 1.0)
        obs = []
        for i in range(self.n_servers):
            obs.extend([
                float(np.clip(self._last_utils[i], 0.0, 1.0)),
                float(np.clip(self._last_queues[i] / max_queue, 0.0, 1.0)),
                float(np.clip(self._last_conns[i] / max_conn, 0.0, 1.0)),
                float(np.tanh(self._last_lats[i] / 100.0)),
                float(np.clip(self._last_delta_queues[i], -1.0, 1.0)),
            ])
        return np.asarray(obs, dtype=np.float32)

    def server_loads(self):
        """Return normalized combined load score per server for heuristic baselines."""
        max_queue = max(float(self.cfg["network"].get("max_queue_len", 16)), 1.0)
        max_conn = max(float(self.cfg["network"].get("max_conn", 4)), 1.0)
        return [
            0.5 * self._last_utils[i]
            + 0.3 * (self._last_queues[i] / max_queue)
            + 0.2 * (self._last_conns[i] / max_conn)
            for i in range(self.n_servers)
        ]

    def server_connections(self):
        return [self._last_conns[i] + self._last_queues[i] for i in range(self.n_servers)]

    def valid_actions(self):
        return list(range(self.action_dim))

    def step(self, action, flow_router=None):
        if action not in self.valid_actions():
            action = 0
        self.default_action = int(action)
        next_time = self.current_time + float(self.cfg["simulation"].get("step", 0.5))
        self._schedule_until(next_time, flow_router=flow_router)
        metrics = self._state_dict()
        reward = self.rewarder(metrics)
        done = self.current_time >= float(self.cfg["simulation"].get("duration", 60.0))
        degraded = [srv.is_degraded(self.current_time) for srv in self.servers.servers]
        info = {
            **metrics,
            "action": int(action),
            "scenario": self.scenario,
            "time": self.current_time,
            "degraded_servers": degraded,
            "burst_active": self.traffic.is_burst_active(self.current_time, self.scenario),
        }
        return self._state(), float(reward), bool(done), info
