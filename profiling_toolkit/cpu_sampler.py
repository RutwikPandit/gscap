#!/usr/bin/env python3
"""
cpu_sampler.py - Per-core CPU utilization sampling via /proc/stat.

Reads /proc/stat at fixed intervals (default 250ms) and computes per-core
utilization deltas. Outputs CSV with one column per core plus an aggregate.

Usage:
    python3 cpu_sampler.py --interval_ms 250 --output cpu_trace.csv
    python3 cpu_sampler.py --interval_ms 100 --output cpu_trace.csv --duration 60
"""

import argparse
import csv
import signal
import sys
import time


def read_stat():
    """Return {core_id_or_'all': (total_ticks, idle_ticks)}."""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if not line.startswith("cpu"):
                continue
            parts = line.split()
            name = parts[0]
            if len(parts) < 8:
                continue
            try:
                vals = [int(x) for x in parts[1:8]]
            except ValueError:
                continue
            total = sum(vals)
            idle = vals[3] + vals[4]  # idle + iowait
            key = "all" if name == "cpu" else name[3:]
            out[key] = (total, idle)
    return out


def util_pct(prev, curr):
    """Compute utilization % from two (total, idle) samples."""
    if prev is None or curr is None:
        return 0.0
    dt = curr[0] - prev[0]
    di = curr[1] - prev[1]
    if dt <= 0:
        return 0.0
    return round(100.0 * (1.0 - di / dt), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval_ms", type=int, default=250)
    p.add_argument("--output", default="cpu_trace.csv")
    p.add_argument("--duration", type=float, default=None,
                   help="Seconds before auto-stop (default: until SIGTERM)")
    args = p.parse_args()

    stop = [False]
    def handle(*_):
        stop[0] = True
    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)

    interval = args.interval_ms / 1000.0
    prev = read_stat()
    cores = sorted([k for k in prev if k != "all"], key=lambda x: int(x))
    header = ["timestamp_s", "elapsed_s", "util_all"] + [f"util_cpu{c}" for c in cores]

    t0 = time.time()
    n = 0
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)

        while not stop[0]:
            time.sleep(interval)
            now = time.time()
            curr = read_stat()
            row = [f"{now:.6f}", f"{now - t0:.3f}",
                   util_pct(prev.get("all"), curr.get("all"))]
            for c in cores:
                row.append(util_pct(prev.get(c), curr.get(c)))
            w.writerow(row)
            prev = curr
            n += 1

            if n % 200 == 0:
                f.flush()
                print(f"  {n} samples, {now - t0:.1f}s elapsed", end="\r", flush=True)

            if args.duration and (now - t0) >= args.duration:
                break

    print(f"\nDone: {n} samples in {time.time() - t0:.1f}s → {args.output}")


if __name__ == "__main__":
    main()
