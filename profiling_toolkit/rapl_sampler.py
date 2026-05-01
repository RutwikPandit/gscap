#!/usr/bin/env python3
"""
rapl_sampler.py — High-resolution CPU power sampling via RAPL sysfs.

Reads energy counters from /sys/class/powercap/intel-rapl at configurable
intervals (default 1ms). Outputs timestamped power readings per domain
(package, core, uncore, dram) to CSV.

Usage:
    sudo python3 rapl_sampler.py --interval_ms 1 --output rapl_trace.csv --duration 60

The 1ms interval matches your proposal's "RAPL at 1ms resolution" for Exp 1.
Note: Actual achievable resolution depends on kernel overhead; typically
1ms is fine on modern kernels. The RAPL counter updates at ~1ms on most
Xeon platforms.
"""

import argparse
import glob
import os
import signal
import sys
import time
import csv


class RAPLReader:
    """Reads RAPL energy counters from sysfs."""

    def __init__(self):
        self.domains = []
        self._discover_domains()

    def _discover_domains(self):
        """Find all RAPL domains (packages and sub-domains)."""
        # Find all packages
        for pkg_path in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            # Skip sub-domains at top level
            basename = os.path.basename(pkg_path)
            if basename.count(":") > 1:
                continue

            pkg_name = self._read_file(os.path.join(pkg_path, "name"))
            energy_path = os.path.join(pkg_path, "energy_uj")
            max_energy_path = os.path.join(pkg_path, "max_energy_range_uj")

            if os.path.exists(energy_path):
                max_energy = int(self._read_file(max_energy_path)) if os.path.exists(max_energy_path) else (1 << 32)
                self.domains.append({
                    "name": f"{pkg_name}_{basename.split(':')[1]}",
                    "path": energy_path,
                    "max_energy_uj": max_energy
                })

            # Find sub-domains (core, uncore, dram)
            for sub_path in sorted(glob.glob(pkg_path + ":*")):
                sub_name = self._read_file(os.path.join(sub_path, "name"))
                sub_energy_path = os.path.join(sub_path, "energy_uj")
                sub_max_path = os.path.join(sub_path, "max_energy_range_uj")

                if os.path.exists(sub_energy_path):
                    sub_max = int(self._read_file(sub_max_path)) if os.path.exists(sub_max_path) else (1 << 32)
                    pkg_id = basename.split(':')[1]
                    self.domains.append({
                        "name": f"{sub_name}_{pkg_id}",
                        "path": sub_energy_path,
                        "max_energy_uj": sub_max
                    })

    def _read_file(self, path):
        with open(path) as f:
            return f.read().strip()

    def read_energy(self):
        """Read current energy counter for all domains (in microjoules)."""
        readings = {}
        for domain in self.domains:
            try:
                with open(domain["path"]) as f:
                    readings[domain["name"]] = int(f.read().strip())
            except (PermissionError, FileNotFoundError, ValueError):
                readings[domain["name"]] = None
        return readings

    def get_domain_names(self):
        return [d["name"] for d in self.domains]

    def get_max_energy(self, domain_name):
        for d in self.domains:
            if d["name"] == domain_name:
                return d["max_energy_uj"]
        return 1 << 32


class RAPLSampler:
    """Samples RAPL counters at fixed intervals and computes power."""

    def __init__(self, interval_ms=1, output_path="rapl_trace.csv"):
        self.interval_s = interval_ms / 1000.0
        self.output_path = output_path
        self.reader = RAPLReader()
        self.running = False

        if not self.reader.domains:
            print("ERROR: No RAPL domains found. Are you running as root?")
            sys.exit(1)

        print(f"Found RAPL domains: {', '.join(self.reader.get_domain_names())}")
        print(f"Sampling interval: {interval_ms}ms")

    def _compute_power_watts(self, prev_uj, curr_uj, dt_s, max_uj):
        """Compute power in watts, handling counter wraparound."""
        if prev_uj is None or curr_uj is None or dt_s <= 0:
            return 0.0
        delta = curr_uj - prev_uj
        if delta < 0:
            # Counter wrapped
            delta += max_uj
        return delta / (dt_s * 1e6)  # µJ / (s * 1e6) = W

    def run(self, duration=None):
        """Sample until duration expires or SIGINT received."""
        self.running = True

        def handle_signal(sig, frame):
            self.running = False
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        domain_names = self.reader.get_domain_names()
        power_cols = [f"power_W_{name}" for name in domain_names]
        header = ["timestamp_s", "elapsed_s"] + power_cols

        start_time = time.time()
        prev_readings = self.reader.read_energy()
        prev_time = time.time()

        sample_count = 0
        with open(self.output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            while self.running:
                # Sleep for interval
                target = prev_time + self.interval_s
                now = time.time()
                if target > now:
                    time.sleep(target - now)

                curr_time = time.time()
                curr_readings = self.reader.read_energy()
                dt = curr_time - prev_time

                # Compute power per domain
                row = [f"{curr_time:.6f}", f"{curr_time - start_time:.6f}"]
                for name in domain_names:
                    power = self._compute_power_watts(
                        prev_readings.get(name),
                        curr_readings.get(name),
                        dt,
                        self.reader.get_max_energy(name)
                    )
                    row.append(f"{power:.3f}")

                writer.writerow(row)
                sample_count += 1

                # Periodic flush
                if sample_count % 1000 == 0:
                    f.flush()
                    elapsed = curr_time - start_time
                    avg_rate = sample_count / elapsed
                    print(f"  {sample_count} samples, {elapsed:.1f}s elapsed, "
                          f"avg {avg_rate:.0f} samples/s", end="\r")

                prev_readings = curr_readings
                prev_time = curr_time

                if duration and (curr_time - start_time) >= duration:
                    break

        elapsed = time.time() - start_time
        print(f"\nDone: {sample_count} samples in {elapsed:.1f}s → {self.output_path}")
        return sample_count


def main():
    parser = argparse.ArgumentParser(description="RAPL power sampler for ML training profiling")
    parser.add_argument("--interval_ms", type=float, default=1.0,
                        help="Sampling interval in milliseconds (default: 1)")
    parser.add_argument("--output", type=str, default="rapl_trace.csv",
                        help="Output CSV path")
    parser.add_argument("--duration", type=float, default=None,
                        help="Duration in seconds (default: run until Ctrl+C)")
    args = parser.parse_args()

    sampler = RAPLSampler(interval_ms=args.interval_ms, output_path=args.output)
    sampler.run(duration=args.duration)


if __name__ == "__main__":
    main()
