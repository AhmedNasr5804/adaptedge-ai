"""Real CPU contention: busy-loop worker processes with a duty cycle, plus a portable load probe."""
from __future__ import annotations

import multiprocessing as mp
import time


def _busy(stop, duty: float, period_s: float = 0.02):
    x = 0
    while not stop.is_set():
        t0 = time.perf_counter()
        busy_until = t0 + duty * period_s
        while time.perf_counter() < busy_until:
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        rest = period_s - (time.perf_counter() - t0)
        if rest > 0 and duty < 1.0:
            time.sleep(rest)


class Workload:
    """Context manager that starts `workers` busy processes at `duty` (0..1) and always cleans them up."""

    def __init__(self, workers: int, duty: float = 1.0):
        self.workers, self.duty = workers, duty
        self.procs, self.stop = [], None

    def __enter__(self):
        if self.workers > 0:
            ctx = mp.get_context("spawn")
            self.stop = ctx.Event()
            self.procs = [ctx.Process(target=_busy, args=(self.stop, self.duty), daemon=True) for _ in range(self.workers)]
            for p in self.procs:
                p.start()
            time.sleep(1.0)  # let the scheduler settle
        return self

    def __exit__(self, *exc):
        if self.stop is not None:
            self.stop.set()
        for p in self.procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        self.procs = []
        return False


PROBE_ITERS = 20000


def load_probe() -> float:
    """Time (ms) for a fixed small integer loop on the calling thread. Its ratio to the idle value is the
    portable telemetry feature used by the predictors (the browser runs the same probe in JS)."""
    t0 = time.perf_counter()
    x = 0
    for i in range(PROBE_ITERS):
        x = (x * 1103515245 + i) & 0x7FFFFFFF
    return (time.perf_counter() - t0) * 1e3


def idle_probe_ms(n: int = 200) -> float:
    import statistics

    return statistics.median(load_probe() for _ in range(n))
