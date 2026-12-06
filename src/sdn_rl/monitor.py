import numpy as np


def jains_fairness_index(utils):
    """Compute Jain's Fairness Index across servers: (sum u_i)^2 / (N * sum u_i^2)."""
    arr = np.asarray(utils, dtype=float)
    n = len(arr)
    if n == 0:
        return 1.0
    denom = float(n) * float(np.sum(arr ** 2))
    if denom <= 1e-12:
        return 1.0
    return float((np.sum(arr) ** 2) / denom)


class NetworkMonitor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.completed = 0
        self.dropped = 0
        self.offered = 0
        self.delays = []
        self.mice_delays = []
        self.elephant_delays = []
        self.mice_completed = 0
        self.elephant_completed = 0
        self.mice_dropped = 0
        self.elephant_dropped = 0
        self.mice_offered = 0
        self.elephant_offered = 0
        self.bits_completed = 0.0
        self.completion_times = []
        self.sla_violations = 0

        self.over_util_steps = 0
        self.under_util_steps = 0
        self.over_under_steps = 0
        self.total_steps = 0
        self._util_sums = None

        self._step_offered = 0
        self._step_dropped = 0
        self._step_delays = []

    def begin_step(self):
        self._step_offered = 0
        self._step_dropped = 0
        self._step_delays = []

    def record_offered(self, flow_class="mice"):
        self.offered += 1
        self._step_offered += 1
        if flow_class == "elephant":
            self.elephant_offered += 1
        else:
            self.mice_offered += 1

    def record_completion(self, delay_ms, size_kb, now, sla_ms=50, flow_class="mice"):
        delay_val = float(delay_ms)
        self.completed += 1
        self.delays.append(delay_val)
        self._step_delays.append(delay_val)
        self.bits_completed += float(size_kb) * 8192.0
        self.completion_times.append(float(now))
        self.sla_violations += int(delay_val > sla_ms)
        if flow_class == "elephant":
            self.elephant_completed += 1
            self.elephant_delays.append(delay_val)
        else:
            self.mice_completed += 1
            self.mice_delays.append(delay_val)

    def record_drop(self, flow_class="mice"):
        self.dropped += 1
        self._step_dropped += 1
        if flow_class == "elephant":
            self.elephant_dropped += 1
        else:
            self.mice_dropped += 1

    def snapshot(self, elapsed, utils, queues=None, max_queue_len=16, record_step=False):
        values = np.asarray(utils if utils else [0.0], dtype=float)
        if record_step:
            self.total_steps += 1
            if self._util_sums is None or len(self._util_sums) != len(values):
                self._util_sums = np.zeros_like(values, dtype=float)
            self._util_sums += values
            is_over = bool(np.any(values > 0.85))
            is_under = bool(np.any(values < 0.20))
            if is_over:
                self.over_util_steps += 1
            if is_under:
                self.under_util_steps += 1
            if is_over or is_under:
                self.over_under_steps += 1

        total = self.completed + self.dropped
        loss = 100.0 * self.dropped / max(self.offered, total, 1)
        step_loss = 100.0 * self._step_dropped / max(self._step_offered, self._step_dropped, 1)

        latency = float(np.mean(self.delays)) if self.delays else 0.0
        p95_latency = float(np.percentile(self.delays, 95)) if self.delays else 0.0
        p99_latency = float(np.percentile(self.delays, 99)) if self.delays else 0.0
        jitter = float(np.std(np.diff(self.delays))) if len(self.delays) > 1 else 0.0

        mice_fct = float(np.mean(self.mice_delays)) if self.mice_delays else 0.0
        mice_p95 = float(np.percentile(self.mice_delays, 95)) if self.mice_delays else 0.0
        elephant_fct = float(np.mean(self.elephant_delays)) if self.elephant_delays else 0.0
        elephant_p95 = float(np.percentile(self.elephant_delays, 95)) if self.elephant_delays else 0.0

        throughput = self.bits_completed / max(float(elapsed), 1e-9) / 1e6
        jains_step = jains_fairness_index(values)
        mean_utils = (self._util_sums / self.total_steps) if (self._util_sums is not None and self.total_steps > 0) else values
        jains = jains_fairness_index(mean_utils)
        steps_den = max(self.total_steps, 1)

        q_arr = np.asarray(queues if queues is not None else [0.0], dtype=float) / max(float(max_queue_len), 1.0)
        step_lat = float(np.mean(self._step_delays)) if self._step_delays else latency
        step_p95 = float(np.percentile(self._step_delays, 95)) if self._step_delays else p95_latency

        return {
            "throughput_mbps": throughput,
            "latency": latency,
            "p95_latency": p95_latency,
            "p99_latency": p99_latency,
            "step_latency": step_lat,
            "step_p95_latency": step_p95,
            "packet_loss": loss,
            "step_loss_pct": step_loss,
            "jitter": jitter,
            "mean_utilization": float(values.mean()),
            "load_imbalance": float(values.std()),
            "util_variance": float(values.var()),
            "queue_imbalance": float(q_arr.std()),
            "jains_fairness": jains,
            "jains_fairness_step": jains_step,
            "over_util_pct": 100.0 * self.over_util_steps / steps_den,
            "under_util_pct": 100.0 * self.under_util_steps / steps_den,
            "over_under_util_pct": 100.0 * self.over_under_steps / steps_den,
            "mice_fct_ms": mice_fct,
            "mice_p95_ms": mice_p95,
            "elephant_fct_ms": elephant_fct,
            "elephant_p95_ms": elephant_p95,
            "completed": self.completed,
            "dropped": self.dropped,
            "offered": self.offered,
            "mice_completed": self.mice_completed,
            "mice_dropped": self.mice_dropped,
            "elephant_completed": self.elephant_completed,
            "elephant_dropped": self.elephant_dropped,
            "sla_violations": self.sla_violations,
        }
