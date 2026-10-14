import simpy
import numpy as np


class SimLink:
    """Single-server link with finite queue and per-edge service capacity."""

    def __init__(self, env, u, v, capacity_mbps, queue_packets, monitor, topology):
        self.env = env
        self.u = u
        self.v = v
        self.capacity = float(capacity_mbps)
        self.queue_packets = int(queue_packets)
        self.monitor = monitor
        self.topology = topology
        self.resource = simpy.Resource(env, capacity=1)
        self.in_system = 0

    def transmit(self, packet):
        # Queue limit includes the packet currently in service.
        if self.in_system >= self.queue_packets:
            self.monitor.record_drop()
            return False

        self.in_system += 1
        edge = self.topology.graph[self.u][self.v]
        try:
            with self.resource.request() as request:
                queued_at = self.env.now
                yield request
                service_start = self.env.now
                service_time = (float(packet["size_kb"]) * 8192.0) / (self.capacity * 1e6)
                edge["active_transmissions"] = edge.get("active_transmissions", 0) + 1
                edge["load_mbps"] = self.capacity
                yield self.env.timeout(service_time)
                # Count only service that actually completed, not queued waiting time.
                edge["busy_time"] = edge.get("busy_time", 0.0) + service_time
                edge["active_transmissions"] = max(0, edge.get("active_transmissions", 1) - 1)
                if edge["active_transmissions"] == 0:
                    edge["load_mbps"] = 0.0
            return True
        finally:
            self.in_system = max(0, self.in_system - 1)


class PacketNetwork:
    def __init__(self, env, topology, monitor, cfg):
        self.env = env
        self.topology = topology
        self.monitor = monitor
        self.cfg = cfg
        self.links = {}
        for u, v, data in topology.graph.edges(data=True):
            capacity = data.get("capacity", cfg["link_capacity_mbps"])
            link = SimLink(env, u, v, capacity, cfg["queue_packets"], monitor, topology)
            self.links[(u, v)] = link
            self.links[(v, u)] = link

    def send(self, flow, path):
        start = self.env.now
        for u, v in zip(path[:-1], path[1:]):
            success = yield self.env.process(
                self.links[(u, v)].transmit({"size_kb": flow.size_kb})
            )
            if not success:
                return False
        noise = np.random.default_rng(int(flow.flow_id)).normal(0, 0.05)
        delay_ms = (self.env.now - start) * 1000.0 + noise
        self.monitor.record_completion(max(delay_ms, 0.01), flow.size_kb, self.env.now)
        return True
