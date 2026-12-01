"""Latency (p50/p95) and resident memory measurement."""
import time

import numpy as np


def rss_mb() -> float:
    """Resident set size of this process in MB (Linux /proc)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return float("nan")


def latency(runtime, x, warmup: int = 20, iters: int = 200) -> dict:
    for _ in range(warmup):
        runtime.run(x)
    before = rss_mb()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        runtime.run(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "iters": iters,
        "rss_mb_after": rss_mb(),
        "rss_mb_delta_during": rss_mb() - before,
    }
