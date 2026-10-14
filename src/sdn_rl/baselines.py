"""
baselines.py — Traditional load-balancing policies for SDN comparison.

Each class exposes:
    select(env) -> int   (index into env.paths)

Policies
--------
1.  ShortestPathPolicy        – fewest hops
2.  RoundRobinPolicy          – strict round-robin
3.  WeightedRoundRobinPolicy  – round-robin weighted by inverse hop-count
4.  LeastLoadedPolicy         – minimum bottleneck utilisation
5.  RandomPolicy              – uniform random
6.  ECMPHashPolicy            – hash(flow_id) mod n  (RFC 2992 ECMP)
7.  PowerOfTwoChoicesPolicy   – sample 2, pick less-loaded (Vöckel 1994)
8.  AdaptiveThresholdPolicy   – stay on path until util ≥ threshold, then switch
"""
import random
import hashlib


# ---------------------------------------------------------------------------
# 1. Shortest Path
# ---------------------------------------------------------------------------
class ShortestPathPolicy:
    """Always route via the path with the fewest hops."""

    def select(self, env) -> int:
        return int(min(range(len(env.paths)), key=lambda i: len(env.paths[i])))


# ---------------------------------------------------------------------------
# 2. Round Robin
# ---------------------------------------------------------------------------
class RoundRobinPolicy:
    """Cycle through all candidate paths in strict round-robin order."""

    def __init__(self):
        self.i = 0

    def select(self, env) -> int:
        n = max(len(env.paths), 1)
        a = self.i % n
        self.i += 1
        return a


# ---------------------------------------------------------------------------
# 3. Weighted Round Robin
# ---------------------------------------------------------------------------
class WeightedRoundRobinPolicy:
    """
    Round-robin weighted inversely by path hop-count.
    Shorter paths receive proportionally more traffic.
    """

    def __init__(self):
        self._seq = []
        self._pos = 0
        self._last_npaths = -1

    def _build_sequence(self, paths):
        lengths = [max(len(p) - 1, 1) for p in paths]
        max_len = max(lengths)
        weights = [max_len * 2 // l for l in lengths]
        seq = []
        for idx, w in enumerate(weights):
            seq.extend([idx] * max(w, 1))
        return seq

    def select(self, env) -> int:
        n = len(env.paths)
        if n != self._last_npaths:
            self._seq = self._build_sequence(env.paths)
            self._pos = 0
            self._last_npaths = n
        a = self._seq[self._pos % len(self._seq)]
        self._pos += 1
        return a


# ---------------------------------------------------------------------------
# 4. Least Loaded
# ---------------------------------------------------------------------------
class LeastLoadedPolicy:
    """Pick the path whose bottleneck link is least utilised."""

    def select(self, env) -> int:
        elapsed = max(env.current_time, 1e-9)
        return int(min(
            range(len(env.paths)),
            key=lambda i: env.topology.path_utilization(env.paths[i], elapsed),
        ))


# ---------------------------------------------------------------------------
# 5. Random
# ---------------------------------------------------------------------------
class RandomPolicy:
    """Uniform random path selection – lower bound baseline."""

    def __init__(self, seed: int = 42):
        self.r = random.Random(seed)

    def select(self, env) -> int:
        return self.r.randrange(max(len(env.paths), 1))


# ---------------------------------------------------------------------------
# 6. ECMP / Hash
# ---------------------------------------------------------------------------
class ECMPHashPolicy:
    """
    Equal-Cost Multi-Path: deterministically hashes the flow-ID to a path.
    Stateless, zero coordination overhead — models hardware ECMP (RFC 2992).
    """

    @staticmethod
    def _hash_flow(flow_id: int) -> int:
        h = hashlib.md5(str(flow_id).encode()).hexdigest()
        return int(h, 16)

    def select(self, env) -> int:
        n = max(len(env.paths), 1)
        flow_id = getattr(env.traffic, "i", 0)
        return self._hash_flow(flow_id) % n


# ---------------------------------------------------------------------------
# 7. Power-of-Two Choices
# ---------------------------------------------------------------------------
class PowerOfTwoChoicesPolicy:
    """
    Sample two random paths; route to the less-loaded one.
    Achieves O(log log n) worst-case load — used in Nginx, HAProxy, AWS ELB.
    """

    def __init__(self, seed: int = 42):
        self.r = random.Random(seed)

    def select(self, env) -> int:
        n = len(env.paths)
        if n <= 1:
            return 0
        i, j = self.r.sample(range(n), 2)
        elapsed = max(env.current_time, 1e-9)
        u_i = env.topology.path_utilization(env.paths[i], elapsed)
        u_j = env.topology.path_utilization(env.paths[j], elapsed)
        return i if u_i <= u_j else j


# ---------------------------------------------------------------------------
# 8. Adaptive Threshold
# ---------------------------------------------------------------------------
class AdaptiveThresholdPolicy:
    """
    Stays on current path until its utilisation exceeds `threshold`,
    then migrates to the globally least-loaded path.
    Models reactive SDN controller re-routing (ONOS / OpenDaylight style).
    """

    def __init__(self, threshold: float = 0.70):
        self.threshold = threshold
        self.current = 0

    def select(self, env) -> int:
        elapsed = max(env.current_time, 1e-9)
        util = env.topology.path_utilization(env.paths[self.current], elapsed)
        if util >= self.threshold:
            self.current = int(min(
                range(len(env.paths)),
                key=lambda i: env.topology.path_utilization(env.paths[i], elapsed),
            ))
        return self.current
