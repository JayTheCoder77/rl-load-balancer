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
        if self.in_system >= self.queue_packets:
            self.monitor.record_drop()
            return False

        self.in_system += 1
        edge = self.topology.graph[self.u][self.v]
        try:
            with self.resource.request() as request:
                yield request
                service_time = (float(packet["size_kb"]) * 8192.0) / (self.capacity * 1e6)
                edge["active_transmissions"] = edge.get("active_transmissions", 0) + 1
                edge["load_mbps"] = self.capacity
                yield self.env.timeout(service_time)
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
        self.monitor.record_completion(
            max(delay_ms, 0.01),
            flow.size_kb,
            self.env.now,
            flow_class=getattr(flow, "flow_class", "mice"),
        )
        return True


class SimServer:
    """SimPy server with finite queue buffer, concurrent slots, and thermal degradation."""

    def __init__(
        self,
        env,
        server_id,
        capacity_mbps,
        max_queue_len,
        max_conn,
        request_timeout_s,
        monitor,
        degrade_enabled=False,
        degrade_start_s=20.0,
        degrade_end_s=60.0,
        degrade_factor=0.35,
    ):
        self.env = env
        self.server_id = int(server_id)
        self.base_capacity_mbps = float(capacity_mbps)
        self.max_queue_len = max(int(max_queue_len), 1)
        self.max_conn = max(int(max_conn), 1)
        self.request_timeout_s = float(request_timeout_s)
        self.monitor = monitor
        self.resource = simpy.Resource(env, capacity=self.max_conn)

        self.degrade_enabled = bool(degrade_enabled)
        self.degrade_start_s = float(degrade_start_s)
        self.degrade_end_s = float(degrade_end_s)
        self.degrade_factor = float(degrade_factor)

        self.active_conn = 0
        self.queue_len = 0
        self.completed = 0
        self.dropped = 0
        self.step_busy_time = 0.0
        self.total_busy_time = 0.0
        self._last_busy_t = 0.0
        self.step_latencies = []
        self.ewma_latency_ms = 0.0
        self._inflight_starts = []

    def is_degraded(self, now=None):
        t = self.env.now if now is None else float(now)
        return self.degrade_enabled and (self.degrade_start_s <= t < self.degrade_end_s)

    def effective_capacity_mbps(self, now=None):
        factor = self.degrade_factor if self.is_degraded(now) else 1.0
        return max(self.base_capacity_mbps * factor, 1e-3)

    def _flush_busy(self, now):
        dt = max(0.0, float(now) - self._last_busy_t)
        if dt > 0.0 and self.active_conn > 0:
            busy = dt * min(1.0, self.active_conn / float(self.max_conn))
            self.step_busy_time += busy
            self.total_busy_time += busy
        self._last_busy_t = float(now)

    def handle(self, flow, propagation_s=0.002):
        flow_class = getattr(flow, "flow_class", "mice")
        if self.resource.count >= self.max_conn or self.queue_len > 0:
            if self.queue_len >= self.max_queue_len:
                self.dropped += 1
                self.monitor.record_drop(flow_class)
                return False
            self.queue_len += 1
            in_queue = True
        else:
            in_queue = False

        queued_at = self.env.now
        req = self.resource.request()
        res = yield req | self.env.timeout(self.request_timeout_s)
        if req not in res:
            req.cancel()
            if in_queue:
                self.queue_len = max(0, self.queue_len - 1)
            self.dropped += 1
            self.monitor.record_drop(flow_class)
            return False

        if in_queue:
            self.queue_len = max(0, self.queue_len - 1)

        self._flush_busy(self.env.now)
        self.active_conn += 1
        self._inflight_starts.append(queued_at)
        try:
            rate_mbps = self.effective_capacity_mbps(self.env.now)
            service_time = (float(flow.size_kb) * 8192.0) / (rate_mbps * 1e6) + propagation_s
            yield self.env.timeout(service_time)
            delay_ms = max((self.env.now - queued_at) * 1000.0, 0.01)
            self.step_latencies.append(delay_ms)
            self.ewma_latency_ms = 0.7 * self.ewma_latency_ms + 0.3 * delay_ms if self.ewma_latency_ms > 0 else delay_ms
            self.completed += 1
            self.monitor.record_completion(delay_ms, flow.size_kb, self.env.now, flow_class=flow_class)
            return True
        finally:
            self._flush_busy(self.env.now)
            self.active_conn = max(0, self.active_conn - 1)
            if queued_at in self._inflight_starts:
                self._inflight_starts.remove(queued_at)
            self.resource.release(req)

    def sample_step(self, now, step_dt):
        """Flush interval busy time and return (util, queue_len, active_conn, latency_ms)."""
        self._flush_busy(now)
        util = float(np.clip(self.step_busy_time / max(float(step_dt), 1e-9), 0.0, 1.0))
        self.step_busy_time = 0.0

        if self.step_latencies:
            lat_ms = float(np.mean(self.step_latencies))
            self.step_latencies.clear()
        elif self._inflight_starts:
            oldest = min(self._inflight_starts)
            lat_ms = max(self.ewma_latency_ms, (float(now) - oldest) * 1000.0)
        else:
            self.ewma_latency_ms *= 0.8
            lat_ms = float(self.ewma_latency_ms)

        return util, self.queue_len, self.active_conn, lat_ms


class ServerCluster:
    """Pool of SimPy servers (Servers 1-4) with dynamic degradation support."""

    def __init__(self, env, monitor, cfg, thermal_enabled=True):
        n_servers = int(cfg.get("servers", 4))
        caps = list(cfg.get("server_capacities_mbps", [60.0] * n_servers))
        if len(caps) < n_servers:
            caps = caps + [caps[-1] if caps else 60.0] * (n_servers - len(caps))
        max_queue = int(cfg.get("max_queue_len", cfg.get("queue_packets", 16)))
        max_conn = int(cfg.get("max_conn", 4))
        timeout_s = float(cfg.get("request_timeout_s", 5.0))
        degrade_idx = int(cfg.get("degrade_server_idx", 1))
        degrade_start = float(cfg.get("degrade_start_s", 20.0))
        degrade_end = float(cfg.get("degrade_end_s", 60.0))
        degrade_factor = float(cfg.get("degrade_factor", 0.35))
        use_thermal = bool(thermal_enabled and cfg.get("thermal_degradation", True))

        self.servers = [
            SimServer(
                env=env,
                server_id=i,
                capacity_mbps=caps[i],
                max_queue_len=max_queue,
                max_conn=max_conn,
                request_timeout_s=timeout_s,
                monitor=monitor,
                degrade_enabled=(use_thermal and i == degrade_idx),
                degrade_start_s=degrade_start,
                degrade_end_s=degrade_end,
                degrade_factor=degrade_factor,
            )
            for i in range(n_servers)
        ]

    def __len__(self):
        return len(self.servers)

    def __getitem__(self, idx):
        return self.servers[idx]

    def dispatch(self, server_idx, flow, propagation_s=0.002):
        idx = int(server_idx) % len(self.servers)
        return self.servers[idx].handle(flow, propagation_s=propagation_s)
