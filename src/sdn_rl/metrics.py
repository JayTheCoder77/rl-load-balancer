import numpy as np
import pandas as pd
from scipy import stats
from .monitor import jains_fairness_index

DEFAULT_AGG_METRICS = [
    "throughput_mbps",
    "latency",
    "p95_latency",
    "p99_latency",
    "mice_fct_ms",
    "elephant_fct_ms",
    "packet_loss",
    "jitter",
    "load_imbalance",
    "jains_fairness",
    "over_util_pct",
    "under_util_pct",
    "sla_violations",
]


def save_records(records, path):
    pd.DataFrame(records).to_csv(path, index=False)


def aggregate(df, group=("algorithm",)):
    cols = [c for c in DEFAULT_AGG_METRICS if c in df.columns]
    return df.groupby(list(group))[cols].agg(["mean", "std", "count"]).reset_index()


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float(np.mean(x)) if len(x) else np.nan, np.nan, np.nan)
    m = x.mean()
    se = stats.sem(x)
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return float(m), float(m - h), float(m + h)


def effect_vs_baseline(df, metric, baseline="shortest_path", candidate="actor_critic"):
    a = df[df.algorithm == baseline][metric].mean()
    b = df[df.algorithm == candidate][metric].mean()
    return float((b - a) / abs(a) * 100) if a else np.nan
