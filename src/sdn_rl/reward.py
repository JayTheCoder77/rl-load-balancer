import numpy as np


class RewardCalculator:
    """Multi-objective tanh-normalized reward penalizing drops, tail latency, and variance."""

    def __init__(self, w):
        self.w = w

    def __call__(self, m):
        t = np.tanh(m.get("throughput_mbps", 0.0) / 50.0)
        l = np.tanh(m.get("step_latency", m.get("latency", 0.0)) / 100.0)
        tl = np.tanh(m.get("step_p95_latency", m.get("p95_latency", 0.0)) / 250.0)
        p = np.tanh(m.get("step_loss_pct", m.get("packet_loss", 0.0)) / 10.0)
        j = np.tanh(m.get("jitter", 0.0) / 50.0)
        imb = np.tanh(m.get("util_variance", m.get("load_imbalance", 0.0)) * 4.0)
        q_imb = np.tanh(m.get("queue_imbalance", 0.0) * 2.0)
        sla = np.tanh(m.get("sla_violations", 0.0) / 20.0)
        return float(
            self.w.get("throughput", 1.0) * t
            - self.w.get("latency", 1.0) * l
            - self.w.get("tail_latency", 0.8) * tl
            - self.w.get("packet_loss", 1.5) * p
            - self.w.get("jitter", 0.5) * j
            - self.w.get("imbalance", 1.0) * imb
            - self.w.get("queue_imbalance", 0.8) * q_imb
            - self.w.get("sla", 0.5) * sla
        )
