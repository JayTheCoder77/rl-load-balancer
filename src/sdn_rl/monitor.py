import numpy as np


class NetworkMonitor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.completed = 0
        self.dropped = 0
        self.delays = []
        self.bits_completed = 0.0
        self.completion_times = []
        self.sla_violations = 0
        self.offered = 0

    def record_offered(self):
        self.offered += 1

    def record_completion(self, delay_ms, size_kb, now, sla_ms=50):
        self.completed += 1
        self.delays.append(float(delay_ms))
        self.bits_completed += float(size_kb) * 8192.0
        self.completion_times.append(float(now))
        self.sla_violations += int(delay_ms > sla_ms)

    def record_drop(self):
        self.dropped += 1

    def snapshot(self, elapsed, utils):
        total = self.completed + self.dropped
        loss = 100.0 * self.dropped / max(self.offered, total, 1)
        latency = float(np.mean(self.delays)) if self.delays else 0.0
        jitter = float(np.std(np.diff(self.delays))) if len(self.delays) > 1 else 0.0
        throughput = self.bits_completed / max(float(elapsed), 1e-9) / 1e6
        values = np.asarray(utils if utils else [0.0], dtype=float)
        return {
            "throughput_mbps": throughput,
            "latency": latency,
            "packet_loss": loss,
            "jitter": jitter,
            "mean_utilization": float(values.mean()),
            "load_imbalance": float(values.std()),
            "completed": self.completed,
            "dropped": self.dropped,
            "offered": self.offered,
            "sla_violations": self.sla_violations,
        }
