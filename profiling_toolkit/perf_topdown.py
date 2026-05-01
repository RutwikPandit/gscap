#!/usr/bin/env python3
"""
perf_topdown.py - Top-Down Microarchitecture Analysis (TMA) wrapper.

Supports profiling a specific PID, a command, or the whole system. The
system-wide mode is useful for launchers such as DeepSpeed that spawn
additional worker processes outside a single PID tree that is easy to track.
"""

import argparse
import json
import re
import shlex
import subprocess


TMA_L1_METRICS = "TopdownL1"
TMA_L2_METRICS = "TopdownL2"

CHARACTERIZATION_EVENTS = [
    "L1-dcache-load-misses",
    "L1-dcache-loads",
    "LLC-load-misses",
    "LLC-loads",
    "instructions",
    "cycles",
    "branch-misses",
    "branches",
    "offcore_response.demand_data_rd.any_response",
]


def uses_pid_target(target_args):
    return bool(target_args) and target_args[0] in {"-p", "--pid"}


def uses_system_wide_target(target_args):
    return bool(target_args) and target_args[0] == "-a"


def run_perf_stat_metrics(target_args, metric_group, duration=None, interval=None, core_list=None):
    cmd = ["perf", "stat", "-M", metric_group, "--json"]

    if interval:
        cmd += ["-I", str(int(interval * 1000))]

    if core_list:
        cmd += ["-C", core_list]

    if duration and not uses_pid_target(target_args) and not interval:
        cmd += ["--timeout", str(int(duration * 1000))]

    cmd += target_args

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=duration + 30 if duration else 300,
    )
    return result.stderr


def run_perf_stat_events(target_args, events, duration=None, interval=None, core_list=None):
    event_str = ",".join(events)
    cmd = ["perf", "stat", "-e", event_str]

    if interval:
        cmd += ["-I", str(int(interval * 1000))]

    if core_list:
        cmd += ["-C", core_list]

    if duration and not interval:
        cmd += ["--timeout", str(int(duration * 1000))]

    cmd += target_args

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=duration + 30 if duration else 300,
    )
    return result.stderr


def parse_perf_stat_output(output):
    results = {}
    for line in output.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("Performance"):
            continue

        if line.startswith("{"):
            try:
                data = json.loads(line)
                if "metric-value" in data:
                    key = data.get("metric-name") or data.get("metric-unit", "unknown")
                    results[key] = data["metric-value"]
                elif "counter-value" in data:
                    results[data.get("event", "unknown")] = data["counter-value"]
                continue
            except json.JSONDecodeError:
                pass

        match = re.match(r"\s*([\d,\.]+)\s+(\S+)", line)
        if match:
            try:
                value = float(match.group(1).replace(",", ""))
                name = match.group(2)
                results[name] = value
            except ValueError:
                pass

    return results


def build_timeseries_command(target_args, duration, interval, core_list=None):
    cmd = ["perf", "stat", "-M", TMA_L1_METRICS, "-I", str(int(interval * 1000))]

    if core_list:
        cmd += ["-C", core_list]

    if uses_pid_target(target_args):
        cmd += ["--timeout", str(int(duration * 1000))]
        cmd += target_args
    elif uses_system_wide_target(target_args):
        cmd += target_args
        cmd += ["--", "sleep", str(duration)]
    else:
        cmd += target_args

    return cmd


def run_tma_profile(target_args, duration, output_path, core_list=None):
    print("=" * 60)
    print("Top-Down Microarchitecture Analysis")
    print("=" * 60)

    all_results = {}

    print("\n[1/3] Running TopDown L1 analysis...")
    try:
        output = run_perf_stat_metrics(target_args, TMA_L1_METRICS, duration=duration, core_list=core_list)
        l1_results = parse_perf_stat_output(output)
        all_results["tma_l1"] = l1_results
        for key, val in l1_results.items():
            if any(cat in key.lower() for cat in ["retiring", "frontend", "backend", "speculation"]):
                print(f"  {key}: {val}")
    except Exception as exc:
        print(f"  TopDown L1 failed: {exc}")
        print("  Tip: Ensure perf_event_paranoid <= 0 and kernel supports TopDown")

    print("\n[2/3] Running TopDown L2 analysis...")
    try:
        output = run_perf_stat_metrics(target_args, TMA_L2_METRICS, duration=duration, core_list=core_list)
        l2_results = parse_perf_stat_output(output)
        all_results["tma_l2"] = l2_results
    except Exception as exc:
        print(f"  TopDown L2 not available: {exc}")
        print("  This is OK - L1 is sufficient for initial characterization")

    print("\n[3/3] Running characterization events...")
    try:
        valid_events = []
        for evt in CHARACTERIZATION_EVENTS:
            test = subprocess.run(
                ["perf", "stat", "-e", evt, "--", "sleep", "0.01"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if test.returncode == 0 and "<not supported>" not in test.stderr:
                valid_events.append(evt)

        if valid_events:
            output = run_perf_stat_events(target_args, valid_events, duration=duration, core_list=core_list)
            all_results["characterization"] = parse_perf_stat_output(output)
            print(f"  Collected {len(all_results['characterization'])} event counters")
        else:
            print("  No characterization events available")
    except Exception as exc:
        print(f"  Characterization events failed: {exc}")

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return all_results


def run_tma_timeseries(target_args, duration, interval, output_path, core_list=None):
    print(f"Running TMA timeseries: {interval}s intervals for {duration}s total")

    cmd = build_timeseries_command(target_args, duration, interval, core_list=core_list)
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=duration + 30,
    )

    if output_path.endswith(".json"):
        raw_path = output_path[:-5] + "_raw.txt"
    else:
        raw_path = output_path + "_raw.txt"

    with open(raw_path, "w") as f:
        f.write(result.stderr)
    print(f"Raw timeseries saved to {raw_path}")

    summary = {
        "mode": "interval",
        "duration_s": duration,
        "interval_s": interval,
        "raw_timeseries_path": raw_path,
        "returncode": result.returncode,
    }
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="perf TopDown Analysis for ML training")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pid", type=int, help="PID to profile")
    group.add_argument("--cmd", type=str, help="Command to profile")
    group.add_argument("--system-wide", action="store_true",
                       help="Profile system-wide across all CPUs/processes")
    parser.add_argument("--duration", type=float, default=30,
                        help="Profiling duration in seconds (default: 30)")
    parser.add_argument("--interval", type=float, default=None,
                        help="Interval for timeseries mode (seconds)")
    parser.add_argument("--output", type=str, default="tma_results.json",
                        help="Output file path")
    parser.add_argument("--cores", type=str, default=None,
                        help="Core list to profile (for example, '0-7')")
    args = parser.parse_args()

    if args.pid:
        target_args = ["-p", str(args.pid)]
    elif args.system_wide:
        target_args = ["-a"]
    else:
        target_args = ["--"] + shlex.split(args.cmd)

    if args.interval:
        run_tma_timeseries(target_args, args.duration, args.interval, args.output, args.cores)
    else:
        run_tma_profile(target_args, args.duration, args.output, args.cores)


if __name__ == "__main__":
    main()
