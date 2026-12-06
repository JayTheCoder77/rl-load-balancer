"""
baselines.py — Traditional load-balancing policies for SDN comparison.

Each class exposes:
    select(env) -> int   (index into env.valid_actions() / servers 0..3)
"""
import hashlib
import random


def _n_actions(env) -> int:
    if hasattr(env, "valid_actions"):
        return max(len(env.valid_actions()), 1)
    return max(len(getattr(env, "paths", [])), 1)


def _loads(env):
    if hasattr(env, "server_loads"):
        return env.server_loads()
    elapsed = max(getattr(env, "current_time", 0.0), 1e-9)
    return [env.topology.path_utilization(p, elapsed) for p in env.paths]


class ShortestPathPolicy:
    """Route via the target with minimum hop count (deterministic tie-break)."""

    def select(self, env) -> int:
        paths = getattr(env, "server_paths", None) or env.paths
        return int(min(range(len(paths)), key=lambda i: len(paths[i])))


class RoundRobinPolicy:
    """Cycle through all servers/paths in strict round-robin order."""

    def __init__(self):
        self.i = 0

    def select(self, env) -> int:
        n = _n_actions(env)
        a = self.i % n
        self.i += 1
        return a


class WeightedRoundRobinPolicy:
    """Round-robin weighted inversely by hop count."""

    def __init__(self):
        self._seq = []
        self._pos = 0
        self._last_n = -1

    def _build_sequence(self, paths):
        lengths = [max(len(p) - 1, 1) for p in paths]
        max_len = max(lengths)
        weights = [max_len * 2 // l for l in lengths]
        seq = []
        for idx, w in enumerate(weights):
            seq.extend([idx] * max(w, 1))
        return seq

    def select(self, env) -> int:
        paths = getattr(env, "server_paths", None) or env.paths
        n = len(paths)
        if n != self._last_n:
            self._seq = self._build_sequence(paths)
            self._pos = 0
            self._last_n = n
        a = self._seq[self._pos % len(self._seq)]
        self._pos += 1
        return a


class LeastLoadedPolicy:
    """Pick the server/path with minimum current load."""

    def select(self, env) -> int:
        loads = _loads(env)
        return int(min(range(len(loads)), key=lambda i: loads[i]))


class LeastConnectionsPolicy:
    """Pick the server with the fewest active + queued connections."""

    def select(self, env) -> int:
        if hasattr(env, "server_connections"):
            conns = env.server_connections()
            return int(min(range(len(conns)), key=lambda i: conns[i]))
        return LeastLoadedPolicy().select(env)


class RandomPolicy:
    """Uniform random server selection — lower-bound baseline."""

    def __init__(self, seed: int = 42):
        self.r = random.Random(seed)

    def select(self, env) -> int:
        return self.r.randrange(_n_actions(env))


class ECMPHashPolicy:
    """
    Deterministic Flow-Hash ECMP baseline (DeepRLB / RFC 2992).
    Hashes client/request ID modulo N (4 servers) deterministically.
    """

    @staticmethod
    def _hash_key(key: str) -> int:
        return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)

    def select_flow(self, flow, n_servers=4) -> int:
        n = n_servers.n_servers if hasattr(n_servers, "n_servers") else int(n_servers)
        flow_id = getattr(flow, "flow_id", flow)
        client_id = getattr(flow, "client_id", "client-0")
        return self._hash_key(f"{client_id}:{flow_id}") % max(n, 1)

    def select(self, env) -> int:
        n = _n_actions(env)
        flow_id = getattr(getattr(env, "traffic", None), "i", 0)
        return self._hash_key(f"client-{flow_id % 64}:{flow_id}") % n


class PowerOfTwoChoicesPolicy:
    """Sample two random servers and pick the less-loaded one."""

    def __init__(self, seed: int = 42):
        self.r = random.Random(seed)

    def select(self, env) -> int:
        loads = _loads(env)
        n = len(loads)
        if n <= 1:
            return 0
        i, j = self.r.sample(range(n), 2)
        return i if loads[i] <= loads[j] else j


class AdaptiveThresholdPolicy:
    """Stay on current server until load >= threshold, then switch to least-loaded."""

    def __init__(self, threshold: float = 0.70):
        self.threshold = threshold
        self.current = 0

    def select(self, env) -> int:
        loads = _loads(env)
        if self.current >= len(loads):
            self.current = 0
        if loads[self.current] >= self.threshold:
            self.current = int(min(range(len(loads)), key=lambda i: loads[i]))
        return self.current
