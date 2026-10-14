import networkx as nx
import numpy as np


class DataCenterTopology:
    """NetworkX data-center topology with configurable per-link capacities."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.graph = nx.Graph()
        self._build()

    @staticmethod
    def _edge_key(u, v):
        return f"{u}-{v}" if u < v else f"{v}-{u}"

    def _build(self):
        for i in range(self.cfg["hosts"]):
            self.graph.add_node(f"h{i}", kind="host")
        for i in range(self.cfg["switches"]):
            self.graph.add_node(f"s{i}", kind="switch")
        for i in range(self.cfg["servers"]):
            self.graph.add_node(f"srv{i}", kind="server")
        for i in range(self.cfg["hosts"]):
            self._link(f"h{i}", f"s{i % self.cfg['switches']}")
        # Multi-homed endpoint links make three distinct h0-to-h1 routes
        # available for controlled routing experiments.
        if self.cfg["switches"] >= 4 and self.cfg["hosts"] >= 2:
            self._link("h0", "s2")
            self._link("h1", "s3")
        n = self.cfg["switches"]
        for i in range(n):
            self._link(f"s{i}", f"s{(i + 1) % n}")
        if n >= 4:
            self._link("s0", "s2")
            self._link("s1", "s3")
        for i in range(self.cfg["servers"]):
            self._link(f"srv{i}", f"s{i % n}")

    def _link(self, u, v):
        overrides = self.cfg.get("link_capacities_mbps", {})
        capacity = overrides.get(self._edge_key(u, v), self.cfg["link_capacity_mbps"])
        self.graph.add_edge(
            u, v, capacity=float(capacity), load_mbps=0.0,
            busy_time=0.0, last_change=0.0, active_transmissions=0
        )

    def reset_loads(self):
        for _, _, data in self.graph.edges(data=True):
            data.update(load_mbps=0.0, busy_time=0.0, last_change=0.0, active_transmissions=0)

    def candidate_paths(self, src, dst, k=3):
        # Stable action semantics for the main h0-to-h1 experiment. The first
        # three paths are intentionally distinct and have documented capacity
        # profiles in configs/default.json.
        preferred = [
            ["h0", "s0", "s1", "h1"],
            ["h0", "s2", "s3", "h1"],
            ["h0", "s2", "s1", "h1"],
        ]
        if src == "h0" and dst == "h1" and all(
            all(self.graph.has_edge(u, v) for u, v in zip(path[:-1], path[1:]))
            for path in preferred
        ):
            return preferred[:k]
        try:
            paths = list(nx.shortest_simple_paths(self.graph, src, dst, weight=lambda u, v, d: 1))
            return paths[:k]
        except nx.NetworkXNoPath:
            return []

    def path_utilization(self, path, elapsed=None):
        if not path or len(path) < 2:
            return 0.0
        if elapsed is not None and elapsed > 0:
            values = [
                min(1.0, self.graph[u][v].get("busy_time", 0.0) / elapsed)
                for u, v in zip(path[:-1], path[1:])
            ]
        else:
            values = [
                self.graph[u][v].get("load_mbps", 0.0) / max(self.graph[u][v]["capacity"], 1e-9)
                for u, v in zip(path[:-1], path[1:])
            ]
        return float(max(values, default=0.0))

    def path_mean_utilization(self, path, elapsed=None):
        if len(path) < 2:
            return 0.0
        if elapsed is not None and elapsed > 0:
            values = [
                min(1.0, self.graph[u][v].get("busy_time", 0.0) / elapsed)
                for u, v in zip(path[:-1], path[1:])
            ]
        else:
            values = [
                self.graph[u][v].get("load_mbps", 0.0) / max(self.graph[u][v]["capacity"], 1e-9)
                for u, v in zip(path[:-1], path[1:])
            ]
        return float(np.mean(values))
