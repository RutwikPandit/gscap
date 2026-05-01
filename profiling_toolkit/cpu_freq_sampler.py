#!/usr/bin/env python3
"""
cpu_freq_sampler.py - Per-core CPU frequency sampling via sysfs cpufreq.

Reads /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq at fixed intervals
and writes a CSV timeseries with one column per core. Used to verify P-state
governor behavior end-to-end (e.g. that `performance` actually pins to max,
that `powersave` pins to min, that `schedutil` adapts).

Usage:
    python3 cpu_freq_sampler.py --interval_ms 250 --output cpu_freq_trace.csv
    python3 cpu_freq_sampler.py --interval_ms 250 --output cpu_freq_trace.csv --duration 60
"""

import argparse
import csv
import glob
import os
import signal
import time


def discover_cores():
    """Return sorted list of CPU core ids that expose cpufreq sysfs."""
    cores = []
    for path in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            cpu_dir = path.split("/cpufreq/")[0]
            cpu_id = int(os.path.basename(cpu_dir).replace("cpu", ""))
            cores.append(cpu_id)
        except ValueError:
            continue
    return sorted(cores)


def read_freq_khz(core):
    """Return current scaling_cur_freq in kHz, or -1 on read error."""
    path = f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_cur_freq"
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return -1


def read_governor(core):
    """Return current scaling_governor string, or '' on read error."""
    path = f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor"
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--interval_ms", type=int, default=250)
    p.add_argument("--output", default="cpu_freq_trace.csv")
    p.add_argument("--duration", type=float, default=None,
                   help="Seconds before auto-stop (default: until SIGTERM)")
    p.add_argument("--governor_log", default=None,
                   help="Optional path to also log governor changes")
    args = p.parse_args()

    stop = [False]
    def handle(*_):
        stop[0] = True
    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)

    cores = discover_cores()
    if not cores:
        print("[fatal] no cpufreq sysfs entries found")
        return

    interval = args.interval_ms / 1000.0
    header = ["timestamp_s", "elapsed_s", "freq_avg_khz"] + [f"freq_cpu{c}_khz" for c in cores]

    last_governor = read_governor(cores[0])
    gov_log_f = open(args.governor_log, "w", newline="") if args.governor_log else None
    if gov_log_f:
        gw = csv.writer(gov_log_f)
        gw.writerow(["timestamp_s", "cpu0_governor"])
        gw.writerow([f"{time.time():.6f}", last_governor])

    t0 = time.time()
    n = 0
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)

        while not stop[0]:
            now = time.time()
            freqs = [read_freq_khz(c) for c in cores]
            valid = [x for x in freqs if x > 0]
            avg = round(sum(valid) / len(valid), 1) if valid else -1
            w.writerow([f"{now:.6f}", f"{now - t0:.3f}", avg, *freqs])
            n += 1

            if gov_log_f:
                cur_gov = read_governor(cores[0])
                if cur_gov != last_governor:
                    gw.writerow([f"{now:.6f}", cur_gov])
                    gov_log_f.flush()
                    last_governor = cur_gov

            if n % 200 == 0:
                f.flush()
                print(f"  {n} samples, {now - t0:.1f}s elapsed", end="\r", flush=True)

            if args.duration and (now - t0) >= args.duration:
                break

            time.sleep(interval)

    if gov_log_f:
        gov_log_f.close()

    print(f"\nDone: {n} samples in {time.time() - t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
