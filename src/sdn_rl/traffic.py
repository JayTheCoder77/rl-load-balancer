from dataclasses import dataclass
import numpy as np


@dataclass
class Flow:
    """Represents a simulated request/flow with size class and client identity."""

    flow_id: int
    src: str
    dst: str
    size_kb: float
    created_at: float
    priority: int = 1
    flow_class: str = "mice"
    client_id: str = "client-0"


class TrafficGenerator:
    """Bimodal Mice/Elephant traffic generator with step-function burst support."""

    def __init__(self, cfg, seed=42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.i = 0

    def rate_for(self, scenario):
        base = float(self.cfg.get("mean_interarrival", 0.12))
        return {
            "low": max(base * 3.0, 0.25),
            "normal": base,
            "medium": base,
            "mixed": max(base * 0.9, 0.04),
            "high": max(base * 0.45, 0.04),
            "burst": base,
            "periodic": base,
            "dynamic": base,
        }.get(scenario, base)

    def is_burst_active(self, now, scenario="medium"):
        """Return True during the configured step-function Poisson burst window."""
        if scenario not in ("burst", "dynamic", "mixed"):
            return False
        start = float(self.cfg.get("burst_start_s", 15.0))
        duration = float(self.cfg.get("burst_duration_s", 15.0))
        return start <= float(now) < (start + duration)

    def _sample_size(self):
        use_bimodal = bool(self.cfg.get("use_bimodal", True))
        if not use_bimodal:
            size = float(self.cfg.get("packet_size_kb", 64.0)) * float(self.rng.lognormal(0.0, 0.15))
            return size, "mice"

        mice_prob = float(np.clip(self.cfg.get("mice_prob", 0.85), 0.80, 0.90))
        mice_lo, mice_hi = self.cfg.get("mice_size_kb_range", [10.0, 50.0])
        el_lo, el_hi = self.cfg.get("elephant_size_kb_range", [5120.0, 51200.0])
        alpha = float(self.cfg.get("elephant_pareto_alpha", 1.5))

        if self.rng.random() < mice_prob:
            return float(self.rng.uniform(float(mice_lo), float(mice_hi))), "mice"

        # Pareto heavy-tailed elephant size (5-50 MB in KB)
        raw_kb = float(el_lo) * (1.0 + float(self.rng.pareto(alpha)))
        return float(np.clip(raw_kb, float(el_lo), float(el_hi))), "elephant"

    def next_flow(self, now, scenario="medium"):
        mean = self.rate_for(scenario)
        if self.is_burst_active(now, scenario):
            mean /= float(self.cfg.get("burst_multiplier", 3.0))
        elif scenario == "burst" and self.rng.random() < float(self.cfg.get("burst_probability", 0.1)):
            mean /= float(self.cfg.get("burst_multiplier", 3.0))

        if scenario == "periodic":
            mean *= 0.45 if int(now) % 10 < 5 else 1.8
        elif scenario == "dynamic":
            mean *= 0.55 if int(now / 10) % 2 == 0 else 1.5

        self.i += 1
        size_kb, flow_class = self._sample_size()
        client_id = f"client-{self.i % 64}"
        flow = Flow(
            flow_id=self.i,
            src="h0",
            dst="h1",
            size_kb=size_kb,
            created_at=float(now),
            priority=1 if flow_class == "mice" else 2,
            flow_class=flow_class,
            client_id=client_id,
        )
        interarrival = float(self.rng.exponential(max(mean, 0.005)))
        return flow, interarrival
