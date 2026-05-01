#!/usr/bin/env python3
"""
cstate_monitor.py - C-state residency tracking per core.

Reads C-state residency counters from /sys/devices/system/cpu/cpuN/cpuidle/
at configurable intervals. This directly measures how much time each core
spends in C0 (active), C1 (halt), C3 (sleep), C6 (deep sleep), etc.

Key insight for this project: the gap between "time spent in C0 during GPU
compute phases" and "time that could be spent in C6" is the governor waste
we want to quantify.

Usage:
    sudo python3 cstate_monitor.py --interval_ms 100 --duration 60 --output cstate_trace.csv
    sudo python3 cstate_monitor.py --cores 0,1,2,3 --interval_ms 50 --output cstate_trace.csv
"""

import argparse
import csv
import glob
import os
import signal
import time


class CStateReader:
    """Reads C-state residency from the sysfs cpuidle interface."""

    def __init__(self, cores=None):
        self.cores = cores or self._detect_cores()
        self.states = self._discover_states()

    def _detect_cores(self):
        """Find all online CPU cores."""
        cores = []
        for cpu_dir in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*")):
            cpu_id = int(os.path.basename(cpu_dir).replace("cpu", ""))
            online_path = os.path.join(cpu_dir, "online")
            # cpu0 does not have an 'online' file - it is always online.
            if not os.path.exists(online_path):
                cores.append(cpu_id)
                continue
            try:
                with open(online_path) as f:
                    if f.read().strip() == "1":
                        cores.append(cpu_id)
            except OSError:
                pass
        return sorted(cores)

    def _discover_states(self):
        """Discover available C-states from cpu0."""
        states = []
        if not self.cores:
            print("WARNING: No online CPU cores detected")
            return states

        cpuidle_path = f"/sys/devices/system/cpu/cpu{self.cores[0]}/cpuidle/"
        if not os.path.isdir(cpuidle_path):
            print("WARNING: cpuidle not available - C-state monitoring disabled")
            return states

        for state_dir in sorted(glob.glob(cpuidle_path + "state*")):
            state_idx = os.path.basename(state_dir)
            try:
                with open(os.path.join(state_dir, "name")) as f:
                    name = f.read().strip()
                with open(os.path.join(state_dir, "latency")) as f:
                    latency_us = int(f.read().strip())
                states.append(
                    {
                        "index": state_idx,
                        "name": name,
                        "latency_us": latency_us,
                    }
                )
            except (OSError, ValueError):
                pass

        if states:
            state_summaries = [
                f"{state['name']}(exit={state['latency_us']}us)"
                for state in states
            ]
            print(f"Discovered C-states: {', '.join(state_summaries)}")
        else:
            print("WARNING: No C-states discovered from cpuidle")

        return states

    def read_residency(self):
        """Read time (us) and usage count for each state on each core.

        Returns dict: {core_id: {state_name: {"time_us": int, "usage": int}}}
        """
        data = {}
        for core in self.cores:
            data[core] = {}
            cpuidle_path = f"/sys/devices/system/cpu/cpu{core}/cpuidle/"
            for state in self.states:
                state_dir = os.path.join(cpuidle_path, state["index"])
                try:
                    with open(os.path.join(state_dir, "time")) as f:
                        time_us = int(f.read().strip())
                    with open(os.path.join(state_dir, "usage")) as f:
                        usage = int(f.read().strip())
                    data[core][state["name"]] = {"time_us": time_us, "usage": usage}
                except (OSError, ValueError):
                    data[core][state["name"]] = {"time_us": 0, "usage": 0}
        return data

    def read_governor_info(self):
        """Read current cpufreq governor and frequency for context."""
        info = {}
        for core in self.cores:
            try:
                gov_path = f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor"
                freq_path = f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_cur_freq"
                with open(gov_path) as f:
                    gov = f.read().strip()
                with open(freq_path) as f:
                    freq_khz = int(f.read().strip())
                info[core] = {"governor": gov, "freq_mhz": freq_khz / 1000}
            except (OSError, ValueError):
                pass
        return info


class CStateMonitor:
    """Monitors C-state residency changes over time."""

    def __init__(self, cores=None, interval_ms=100, output_path="cstate_trace.csv"):
        self.interval_s = interval_ms / 1000.0
        self.output_path = output_path
        self.reader = CStateReader(cores)
        self.running = False

    def run(self, duration=None):
        self.running = True

        def handle_signal(sig, frame):
            del sig, frame
            self.running = False

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        cores = self.reader.cores
        states = self.reader.states
        state_names = [s["name"] for s in states]

        header = ["timestamp_s", "elapsed_s"]
        for core in cores:
            for sname in state_names:
                header.append(f"cpu{core}_{sname}_delta_us")
                header.append(f"cpu{core}_{sname}_entries")
            header.append(f"cpu{core}_C0_pct")
            header.append(f"cpu{core}_freq_mhz")
        for sname in state_names:
            header.append(f"avg_{sname}_pct")
        header.append("avg_C0_pct")

        start_time = time.time()
        prev_data = self.reader.read_residency()
        prev_time = time.time()

        sample_count = 0
        with open(self.output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            while self.running:
                time.sleep(self.interval_s)
                curr_time = time.time()
                curr_data = self.reader.read_residency()
                dt_us = (curr_time - prev_time) * 1e6

                row = [f"{curr_time:.6f}", f"{curr_time - start_time:.6f}"]
                freq_info = self.reader.read_governor_info()

                agg_state_us = {s: 0.0 for s in state_names}
                total_dt_us_all_cores = 0.0

                for core in cores:
                    total_idle_us = 0.0
                    for sname in state_names:
                        prev_t = prev_data.get(core, {}).get(sname, {}).get("time_us", 0)
                        curr_t = curr_data.get(core, {}).get(sname, {}).get("time_us", 0)
                        prev_u = prev_data.get(core, {}).get(sname, {}).get("usage", 0)
                        curr_u = curr_data.get(core, {}).get(sname, {}).get("usage", 0)

                        delta_us = curr_t - prev_t
                        delta_usage = curr_u - prev_u
                        if delta_us < 0:
                            delta_us = 0

                        row.append(f"{delta_us:.0f}")
                        row.append(f"{delta_usage}")
                        total_idle_us += delta_us
                        agg_state_us[sname] += delta_us

                    c0_us = max(0, dt_us - total_idle_us)
                    c0_pct = (c0_us / dt_us * 100) if dt_us > 0 else 0
                    row.append(f"{c0_pct:.1f}")
                    total_dt_us_all_cores += dt_us

                    freq = freq_info.get(core, {}).get("freq_mhz", 0)
                    row.append(f"{freq:.0f}")

                for sname in state_names:
                    pct = (
                        agg_state_us[sname] / total_dt_us_all_cores * 100
                        if total_dt_us_all_cores > 0
                        else 0
                    )
                    row.append(f"{pct:.1f}")

                total_idle_pct = (
                    sum(agg_state_us[s] / total_dt_us_all_cores * 100 for s in state_names)
                    if total_dt_us_all_cores > 0
                    else 0
                )
                avg_c0 = max(0, 100 - total_idle_pct)
                row.append(f"{avg_c0:.1f}")

                writer.writerow(row)
                sample_count += 1

                if sample_count % 100 == 0:
                    f.flush()
                    print(f"  {sample_count} samples, avg C0: {avg_c0:.1f}%", end="\r")

                prev_data = curr_data
                prev_time = curr_time

                if duration and (curr_time - start_time) >= duration:
                    break

        elapsed = time.time() - start_time
        print(f"\nDone: {sample_count} samples in {elapsed:.1f}s -> {self.output_path}")


def print_snapshot(reader):
    """Print a one-shot snapshot of current C-state residency."""
    data = reader.read_residency()
    freq_info = reader.read_governor_info()

    print("\nCurrent C-State Snapshot:")
    print("-" * 60)
    for core in reader.cores[:8]:
        states_str = "  ".join(
            f"{name}: {info['time_us'] / 1e6:.1f}s ({info['usage']} entries)"
            for name, info in data[core].items()
        )
        freq = freq_info.get(core, {}).get("freq_mhz", 0)
        gov = freq_info.get(core, {}).get("governor", "?")
        print(f"  CPU{core} [{gov} @ {freq:.0f}MHz]: {states_str}")

    if len(reader.cores) > 8:
        print(f"  ... and {len(reader.cores) - 8} more cores")


def main():
    parser = argparse.ArgumentParser(description="C-state residency monitor")
    parser.add_argument("--cores", type=str, default=None, help="Comma-separated core list")
    parser.add_argument(
        "--interval_ms",
        type=float,
        default=100,
        help="Sampling interval in ms (default: 100)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Duration in seconds (default: run until Ctrl+C)",
    )
    parser.add_argument("--output", type=str, default="cstate_trace.csv", help="Output CSV path")
    parser.add_argument("--snapshot", action="store_true", help="Print one-shot snapshot and exit")
    args = parser.parse_args()

    cores = None
    if args.cores:
        cores = [int(c) for c in args.cores.split(",")]

    reader = CStateReader(cores)

    if args.snapshot:
        print_snapshot(reader)
        return

    monitor = CStateMonitor(cores=cores, interval_ms=args.interval_ms, output_path=args.output)
    monitor.run(duration=args.duration)


if __name__ == "__main__":
    main()
