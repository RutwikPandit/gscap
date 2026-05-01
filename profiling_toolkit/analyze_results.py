#!/usr/bin/env python3
"""
analyze_results.py - Post-processing for profiling data.

Reads CPU power traces, GPU telemetry traces, C-state traces, perf/TMA outputs,
and optional phase traces
to produce:
1. Power timeline plots
2. C-state residency summaries
3. perf TopDown summaries and timelines
4. Idle window distribution summaries
5. A text summary suitable for project handoff or writeup notes

Usage:
    python3 analyze_results.py --input results/train_llm_run1
    python3 analyze_results.py --input results/train_llm_run1 --phase_trace phase_trace.csv
"""

import argparse
import bisect
import csv
import json
import os
import re
import statistics
import sys

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not available - generating text summaries only")

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


TOPDOWN_METRICS = [
    "Retiring",
    "Frontend_Bound",
    "Backend_Bound",
    "Bad_Speculation",
]


def safe_float(value):
    """Convert a value to float when possible."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_or_none(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return statistics.mean(values)


def pearson_correlation(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    if den_x <= 0 or den_y <= 0:
        return None
    return num / ((den_x * den_y) ** 0.5)


def load_csv(path):
    """Load a CSV file into a list of dicts."""
    if not os.path.exists(path):
        print(f"  File not found: {path}")
        return []
    with open(path) as f:
        reader = csv.DictReader(f)
        return list(reader)


def load_json(path):
    """Load a JSON file if present."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def estimate_total_energy_joules(values, duration_s):
    """Estimate energy by average power over total trace duration."""
    if not values or duration_s <= 0:
        return 0.0
    return statistics.mean(values) * duration_s


def analyze_rapl(input_dir, output_dir):
    """Analyze the RAPL power trace."""
    print("\n--- RAPL Power Analysis ---")
    rapl_path = os.path.join(input_dir, "rapl_trace.csv")
    data = load_csv(rapl_path)
    if not data:
        return None

    power_cols = [c for c in data[0].keys() if c.startswith("power_W_")]
    elapsed = [safe_float(row.get("elapsed_s")) for row in data]
    elapsed = [x for x in elapsed if x is not None]
    if not elapsed:
        print("  No elapsed timestamps found in RAPL trace.")
        return None

    duration_s = elapsed[-1]
    print(f"  Samples: {len(data)}")
    print(f"  Duration: {duration_s:.1f}s")
    print(f"  Domains: {', '.join(c.replace('power_W_', '') for c in power_cols)}")

    domain_summary = {}
    for col in power_cols:
        values = [safe_float(row.get(col)) for row in data]
        values = [v for v in values if v is not None and v > 0]
        if not values:
            continue

        domain = col.replace("power_W_", "")
        mean_w = statistics.mean(values)
        min_w = min(values)
        max_w = max(values)
        total_j = estimate_total_energy_joules(values, duration_s)

        domain_summary[domain] = {
            "mean_w": mean_w,
            "min_w": min_w,
            "max_w": max_w,
            "energy_j": total_j,
        }

        print(f"\n  {domain}:")
        print(f"    Mean power:   {mean_w:.2f} W")
        print(f"    Min power:    {min_w:.2f} W")
        print(f"    Max power:    {max_w:.2f} W")
        print(f"    Total energy: {total_j:.1f} J")

    if HAS_MATPLOTLIB and len(data) > 10 and power_cols:
        fig, axes = plt.subplots(len(power_cols), 1, figsize=(14, 3 * len(power_cols)), sharex=True)
        if len(power_cols) == 1:
            axes = [axes]

        full_elapsed = [safe_float(row.get("elapsed_s", 0)) or 0.0 for row in data]
        for ax, col in zip(axes, power_cols):
            values = [safe_float(row.get(col, 0)) or 0.0 for row in data]
            ax.plot(full_elapsed, values, linewidth=0.6, alpha=0.9)
            ax.set_ylabel("Power (W)")
            ax.set_title(col.replace("power_W_", "").upper())
            ax.grid(True, alpha=0.3)

            if HAS_NUMPY and len(values) > 100:
                window = min(100, max(10, len(values) // 10))
                rolling = np.convolve(values, np.ones(window) / window, mode="valid")
                ax.plot(
                    full_elapsed[window - 1 :],
                    rolling,
                    color="red",
                    linewidth=1.2,
                    label=f"Rolling avg ({window} samples)",
                )
                ax.legend()

        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()
        plot_path = os.path.join(output_dir, "rapl_power_timeline.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"\n  Plot saved: {plot_path}")

    return {
        "samples": len(data),
        "duration_s": duration_s,
        "domains": domain_summary,
    }


def analyze_gpu(input_dir, output_dir):
    """Analyze GPU telemetry collected through nvidia-smi."""
    print("\n--- GPU Telemetry Analysis ---")
    gpu_path = os.path.join(input_dir, "gpu_trace.csv")
    data = load_csv(gpu_path)
    if not data:
        return None

    elapsed = [safe_float(row.get("elapsed_s")) for row in data]
    elapsed = [x for x in elapsed if x is not None]
    if not elapsed:
        print("  No elapsed timestamps found in GPU trace.")
        return None

    duration_s = elapsed[-1]
    gpu_prefixes = sorted(
        {
            key.split("_", 1)[0]
            for key in data[0].keys()
            if key.startswith("gpu") and "_" in key
        }
    )
    if not gpu_prefixes:
        print("  No GPU telemetry columns found.")
        return None

    print(f"  Samples: {len(data)}")
    print(f"  Duration: {duration_s:.1f}s")
    print(f"  GPUs: {', '.join(gpu_prefixes)}")

    summary = {"samples": len(data), "duration_s": duration_s, "gpus": {}}
    for prefix in gpu_prefixes:
        power_values = [safe_float(row.get(f"{prefix}_power_W")) for row in data]
        util_values = [safe_float(row.get(f"{prefix}_util_pct")) for row in data]
        mem_util_values = [safe_float(row.get(f"{prefix}_mem_util_pct")) for row in data]
        sm_clock_values = [safe_float(row.get(f"{prefix}_sm_clock_MHz")) for row in data]
        mem_clock_values = [safe_float(row.get(f"{prefix}_mem_clock_MHz")) for row in data]
        temp_values = [safe_float(row.get(f"{prefix}_temp_C")) for row in data]

        power_values = [v for v in power_values if v is not None]
        util_values = [v for v in util_values if v is not None]
        mem_util_values = [v for v in mem_util_values if v is not None]
        sm_clock_values = [v for v in sm_clock_values if v is not None]
        mem_clock_values = [v for v in mem_clock_values if v is not None]
        temp_values = [v for v in temp_values if v is not None]

        if not any([power_values, util_values, mem_util_values, sm_clock_values, mem_clock_values, temp_values]):
            continue

        active_fraction = None
        if util_values:
            active_fraction = sum(1 for v in util_values if v >= 10.0) / len(util_values)

        summary["gpus"][prefix] = {
            "mean_power_w": statistics.mean(power_values) if power_values else None,
            "max_power_w": max(power_values) if power_values else None,
            "mean_util_pct": statistics.mean(util_values) if util_values else None,
            "mean_mem_util_pct": statistics.mean(mem_util_values) if mem_util_values else None,
            "mean_sm_clock_mhz": statistics.mean(sm_clock_values) if sm_clock_values else None,
            "mean_mem_clock_mhz": statistics.mean(mem_clock_values) if mem_clock_values else None,
            "mean_temp_c": statistics.mean(temp_values) if temp_values else None,
            "active_fraction": active_fraction,
        }

        print(f"\n  {prefix}:")
        if power_values:
            print(
                f"    Mean power:   {statistics.mean(power_values):.2f} W "
                f"(max {max(power_values):.2f} W)"
            )
        if util_values:
            print(f"    Mean util:    {statistics.mean(util_values):.1f}%")
        if mem_util_values:
            print(f"    Mean mem util:{statistics.mean(mem_util_values):.1f}%")
        if sm_clock_values:
            print(f"    Mean SM clock:{statistics.mean(sm_clock_values):.1f} MHz")
        if mem_clock_values:
            print(f"    Mean mem clk: {statistics.mean(mem_clock_values):.1f} MHz")
        if temp_values:
            print(f"    Mean temp:    {statistics.mean(temp_values):.1f} C")
        if active_fraction is not None:
            print(f"    Active frac:  {active_fraction * 100:.1f}% (util >= 10%)")

    if HAS_MATPLOTLIB and summary["gpus"]:
        full_elapsed = [safe_float(row.get("elapsed_s", 0)) or 0.0 for row in data]
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        for prefix in gpu_prefixes:
            if prefix not in summary["gpus"]:
                continue
            power = [safe_float(row.get(f"{prefix}_power_W", 0)) or 0.0 for row in data]
            util = [safe_float(row.get(f"{prefix}_util_pct", 0)) or 0.0 for row in data]
            sm_clock = [safe_float(row.get(f"{prefix}_sm_clock_MHz", 0)) or 0.0 for row in data]

            axes[0].plot(full_elapsed, power, linewidth=0.8, label=prefix)
            axes[1].plot(full_elapsed, util, linewidth=0.8, label=prefix)
            axes[2].plot(full_elapsed, sm_clock, linewidth=0.8, label=prefix)

        axes[0].set_ylabel("Power (W)")
        axes[0].set_title("GPU Power Timeline")
        axes[1].set_ylabel("Utilization (%)")
        axes[1].set_title("GPU Utilization Timeline")
        axes[2].set_ylabel("SM Clock (MHz)")
        axes[2].set_xlabel("Time (s)")
        axes[2].set_title("GPU SM Clock Timeline")

        for ax in axes:
            ax.grid(True, alpha=0.3)
            ax.legend()

        plt.tight_layout()
        plot_path = os.path.join(output_dir, "gpu_telemetry_timeline.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"\n  Plot saved: {plot_path}")

    return summary if summary["gpus"] else None


def analyze_cstate(input_dir, output_dir):
    """Analyze the C-state residency trace."""
    print("\n--- C-State Residency Analysis ---")
    cstate_path = os.path.join(input_dir, "cstate_trace.csv")
    data = load_csv(cstate_path)
    if not data:
        return None

    if "avg_C0_pct" not in data[0]:
        print("  avg_C0_pct column not found in C-state trace.")
        return None

    c0_values = [safe_float(row.get("avg_C0_pct")) for row in data]
    c0_values = [v for v in c0_values if v is not None]
    elapsed = [safe_float(row.get("elapsed_s")) for row in data]
    elapsed = [v for v in elapsed if v is not None]
    if not c0_values or not elapsed:
        print("  Could not parse C-state trace values.")
        return None

    mean_c0 = statistics.mean(c0_values)
    idle_threshold = 20.0
    idle_periods = sum(1 for v in c0_values if v < idle_threshold)
    waste_samples = [v for v in c0_values if 0 < v < idle_threshold]

    print(f"  Samples: {len(c0_values)}")
    print(f"  Average C0 (active): {mean_c0:.1f}%")
    print(f"  Average idle: {100 - mean_c0:.1f}%")
    print(
        f"  Periods with C0 < {idle_threshold:.0f}%: "
        f"{idle_periods} ({idle_periods / len(c0_values) * 100:.1f}%)"
    )
    if waste_samples:
        print(
            f"  Average C0 during idle periods: "
            f"{statistics.mean(waste_samples):.1f}% (governor waste)"
        )

    state_means = {}
    for col in data[0].keys():
        if col.startswith("avg_") and col.endswith("_pct") and col != "avg_C0_pct":
            state_name = col[len("avg_") : -len("_pct")]
            values = [safe_float(row.get(col)) for row in data]
            values = [v for v in values if v is not None]
            if values:
                state_means[state_name] = statistics.mean(values)

    if state_means:
        print("\n  Average idle-state residency:")
        for state_name, mean_pct in sorted(state_means.items(), key=lambda item: item[1], reverse=True):
            print(f"    {state_name}: {mean_pct:.1f}%")

    if HAS_MATPLOTLIB:
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(elapsed[: len(c0_values)], c0_values, linewidth=0.6, alpha=0.9, color="blue")
        ax.axhline(
            y=idle_threshold,
            color="red",
            linestyle="--",
            alpha=0.5,
            label=f"Idle threshold ({idle_threshold:.0f}%)",
        )
        ax.fill_between(elapsed[: len(c0_values)], 0, c0_values, alpha=0.3)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("C0 Active (%)")
        ax.set_title("CPU Active Time (C0 Residency)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = os.path.join(output_dir, "cstate_c0_timeline.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Plot saved: {plot_path}")

    return {
        "samples": len(c0_values),
        "mean_c0_pct": mean_c0,
        "mean_idle_pct": 100 - mean_c0,
        "idle_period_fraction": idle_periods / len(c0_values),
        "mean_idle_waste_c0_pct": statistics.mean(waste_samples) if waste_samples else None,
        "state_means_pct": state_means,
    }


def resolve_perf_raw_path(input_dir, raw_path_hint):
    """Resolve the raw perf timeseries path from the summary JSON."""
    candidates = []
    if raw_path_hint:
        candidates.append(raw_path_hint)
        candidates.append(os.path.join(input_dir, raw_path_hint))
        candidates.append(os.path.join(input_dir, os.path.basename(raw_path_hint)))
    candidates.append(os.path.join(input_dir, "tma_results_raw.txt"))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def parse_perf_interval_raw(raw_path):
    """Parse interval-mode perf TopDown output."""
    metric_pattern = re.compile(
        r"^\s*(?P<time>\d+\.\d+)\s+.*?#\s*(?P<metric_value>\d+(?:\.\d+)?)\s+"
        r"(?P<metric_name>[A-Za-z0-9_]+)"
    )
    samples = {}

    with open(raw_path) as f:
        for line in f:
            match = metric_pattern.match(line)
            if not match:
                continue

            metric_name = match.group("metric_name")
            if metric_name not in TOPDOWN_METRICS:
                continue

            timestamp_s = float(match.group("time"))
            metric_value = float(match.group("metric_value"))
            samples.setdefault(timestamp_s, {})[metric_name] = metric_value

    ordered_times = sorted(samples.keys())
    metric_summary = {}
    for metric_name in TOPDOWN_METRICS:
        values = [samples[t][metric_name] for t in ordered_times if metric_name in samples[t]]
        if values:
            metric_summary[metric_name] = {
                "mean_ratio": statistics.mean(values),
                "min_ratio": min(values),
                "max_ratio": max(values),
                "samples": len(values),
            }

    return ordered_times, samples, metric_summary


def extract_topdown_metrics_from_summary(summary_dict):
    """Extract TopDown metrics from non-interval summary mode."""
    extracted = {}
    if not isinstance(summary_dict, dict):
        return extracted

    for key, value in summary_dict.items():
        numeric_value = safe_float(value)
        if numeric_value is None:
            continue
        lower_key = key.lower()
        for metric_name in TOPDOWN_METRICS:
            if metric_name.lower() in lower_key:
                extracted[metric_name] = numeric_value
    return extracted


def analyze_perf(input_dir, output_dir):
    """Analyze perf/TMA outputs."""
    print("\n--- perf TopDown Analysis ---")
    summary_path = os.path.join(input_dir, "tma_results.json")
    perf_log_path = os.path.join(input_dir, "perf_topdown.log")
    summary = load_json(summary_path)
    if summary is None:
        print("  No perf summary found.")
        return None

    if summary.get("mode") == "interval":
        raw_path = resolve_perf_raw_path(input_dir, summary.get("raw_timeseries_path"))
        if raw_path is None:
            print("  Interval-mode summary found, but raw perf output is missing.")
            return {
                "mode": "interval",
                "duration_s": summary.get("duration_s"),
                "interval_s": summary.get("interval_s"),
                "returncode": summary.get("returncode"),
                "metric_summary": {},
            }

        ordered_times, samples, metric_summary = parse_perf_interval_raw(raw_path)
        print(f"  Mode: interval")
        print(f"  Duration: {summary.get('duration_s', 'N/A')}s")
        print(f"  Interval: {summary.get('interval_s', 'N/A')}s")
        print(f"  Raw file: {raw_path}")
        print(f"  Return code: {summary.get('returncode', 'N/A')}")
        print(f"  Parsed intervals: {len(ordered_times)}")

        if metric_summary:
            dominant_metric = max(metric_summary.items(), key=lambda item: item[1]["mean_ratio"])[0]
            print(f"  Dominant TopDown category: {dominant_metric}")
            print("\n  Average TopDown shares:")
            for metric_name in TOPDOWN_METRICS:
                if metric_name not in metric_summary:
                    continue
                stats = metric_summary[metric_name]
                print(
                    f"    {metric_name}: "
                    f"avg={stats['mean_ratio'] * 100:.1f}% "
                    f"min={stats['min_ratio'] * 100:.1f}% "
                    f"max={stats['max_ratio'] * 100:.1f}%"
                )
        else:
            dominant_metric = None
            print("  No TopDown interval metrics could be parsed from the raw perf output.")

        if HAS_MATPLOTLIB and ordered_times and metric_summary:
            fig, ax = plt.subplots(figsize=(14, 5))
            start_time = ordered_times[0]
            x_values = [t - start_time for t in ordered_times]
            for metric_name in TOPDOWN_METRICS:
                y_values = []
                for timestamp_s in ordered_times:
                    value = samples[timestamp_s].get(metric_name)
                    y_values.append((value or 0.0) * 100.0)
                ax.plot(x_values, y_values, marker="o", linewidth=1.0, label=metric_name)

            ax.set_xlabel("Time since first perf sample (s)")
            ax.set_ylabel("TopDown share (%)")
            ax.set_title("perf TopDown Timeline")
            ax.set_ylim(0, 100)
            ax.grid(True, alpha=0.3)
            ax.legend()
            plt.tight_layout()
            plot_path = os.path.join(output_dir, "perf_topdown_timeline.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"  Plot saved: {plot_path}")

        return {
            "mode": "interval",
            "duration_s": summary.get("duration_s"),
            "interval_s": summary.get("interval_s"),
            "returncode": summary.get("returncode"),
            "raw_path": raw_path,
            "metric_summary": metric_summary,
            "dominant_metric": dominant_metric,
            "perf_log_path": perf_log_path if os.path.exists(perf_log_path) else None,
        }

    l1_metrics = extract_topdown_metrics_from_summary(summary.get("tma_l1"))
    l2_metrics = extract_topdown_metrics_from_summary(summary.get("tma_l2"))
    characterization = summary.get("characterization", {}) if isinstance(summary.get("characterization"), dict) else {}

    print("  Mode: summary")
    if l1_metrics:
        print("  TopDown L1 metrics:")
        for metric_name, value in l1_metrics.items():
            print(f"    {metric_name}: {value}")
    if l2_metrics:
        print("  TopDown L2 metrics:")
        for metric_name, value in l2_metrics.items():
            print(f"    {metric_name}: {value}")
    if characterization:
        print(f"  Characterization counters collected: {len(characterization)}")

    return {
        "mode": "summary",
        "l1_metrics": l1_metrics,
        "l2_metrics": l2_metrics,
        "characterization_count": len(characterization),
        "perf_log_path": perf_log_path if os.path.exists(perf_log_path) else None,
    }


def analyze_idle_windows(input_dir, output_dir, phase_trace_path=None):
    """Analyze idle windows or derive them from a phase trace."""
    print("\n--- Idle Window Analysis ---")

    idle_path = None
    for fname in os.listdir(input_dir):
        if "idle_windows" in fname and fname.endswith(".csv"):
            idle_path = os.path.join(input_dir, fname)
            break

    if not idle_path:
        phase_path = phase_trace_path or os.path.join(input_dir, "phase_trace.csv")
        if os.path.exists(phase_path):
            print("  Found phase trace - extracting idle windows...")
            return _extract_idle_from_phases(phase_path, input_dir, output_dir)
        print("  No idle window data found.")
        print("  Run training with idle_window_instrumentation.py to generate this data.")
        return None

    data = load_csv(idle_path)
    if not data:
        return None

    durations = [safe_float(row.get("duration_ms")) for row in data]
    durations = [v for v in durations if v is not None]
    if not durations:
        print("  Idle window file exists but no duration_ms values were parsed.")
        return None

    print(f"  Idle windows: {len(durations)}")
    print(f"  Mean duration: {statistics.mean(durations):.3f} ms")
    if len(durations) > 1:
        print(f"  Stdev: {statistics.stdev(durations):.3f} ms")
    print(f"  Min: {min(durations):.3f} ms")
    print(f"  Max: {max(durations):.3f} ms")
    print(f"  Median: {statistics.median(durations):.3f} ms")

    c6_count = sum(1 for d in durations if d > 0.5)
    c3_count = sum(1 for d in durations if 0.05 < d <= 0.5)
    c1_count = sum(1 for d in durations if d <= 0.05)

    print("\n  C-state eligibility:")
    print(f"    C6 (>500us):    {c6_count:>5} ({c6_count / len(durations) * 100:.1f}%)")
    print(f"    C3 (50-500us):  {c3_count:>5} ({c3_count / len(durations) * 100:.1f}%)")
    print(f"    C1 (<50us):     {c1_count:>5} ({c1_count / len(durations) * 100:.1f}%)")

    cv = None
    autocorr = None
    if len(durations) > 2:
        cv = statistics.stdev(durations) / statistics.mean(durations) if statistics.mean(durations) > 0 else float("inf")
        print("\n  Predictability:")
        print(f"    Coefficient of variation: {cv:.3f}")
        if cv < 0.1:
            print("    Highly predictable - a history-table predictor should work well.")
        elif cv < 0.3:
            print("    Moderately predictable - an EMA predictor should adapt.")
        else:
            print("    Variable - per-phase prediction may be necessary.")

        if HAS_NUMPY and len(durations) > 10:
            duration_array = np.array(durations)
            autocorr = np.corrcoef(duration_array[:-1], duration_array[1:])[0, 1]
            print(f"    Lag-1 autocorrelation: {autocorr:.3f}")
            if autocorr > 0.8:
                print("    Strong temporal correlation - a simple predictor may be sufficient.")

    c0_idle_power_w = 10.0
    c6_power_w = 0.5
    transition_energy_j = 10e-6
    total_idle_s = sum(durations) / 1000.0
    energy_at_c0 = total_idle_s * c0_idle_power_w
    energy_at_c6 = total_idle_s * c6_power_w + len(durations) * transition_energy_j
    savings_j = energy_at_c0 - energy_at_c6

    print("\n  Estimated energy waste (rough):")
    print(f"    Total idle time:   {total_idle_s:.2f} s")
    print(f"    Energy at C0:      {energy_at_c0:.2f} J")
    print(f"    Energy at C6:      {energy_at_c6:.2f} J")
    if energy_at_c0 > 0:
        print(f"    Potential savings: {savings_j:.2f} J ({savings_j / energy_at_c0 * 100:.1f}%)")

    if HAS_MATPLOTLIB:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(durations, bins=50, edgecolor="black", alpha=0.7)
        axes[0].axvline(x=0.5, color="red", linestyle="--", label="C6 threshold (500us)")
        axes[0].axvline(x=0.05, color="orange", linestyle="--", label="C3 threshold (50us)")
        axes[0].set_xlabel("Idle Window Duration (ms)")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Idle Window Distribution")
        axes[0].legend()

        axes[1].plot(range(len(durations)), durations, linewidth=0.6, alpha=0.9)
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Idle Duration (ms)")
        axes[1].set_title("Idle Window Duration Over Time")
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, "idle_window_analysis.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"\n  Plot saved: {plot_path}")

    return {
        "idle_windows": len(durations),
        "mean_duration_ms": statistics.mean(durations),
        "median_duration_ms": statistics.median(durations),
        "max_duration_ms": max(durations),
        "c6_fraction": c6_count / len(durations),
        "c3_fraction": c3_count / len(durations),
        "c1_fraction": c1_count / len(durations),
        "predictability_cv": cv,
        "lag1_autocorrelation": autocorr,
        "estimated_savings_j": savings_j,
    }


def _extract_idle_from_phases(phase_path, input_dir, output_dir):
    """Extract idle windows from a phase trace and analyze them."""
    data = load_csv(phase_path)
    idle_windows = []

    gpu_start = None
    for row in data:
        phase = row.get("phase")
        timestamp_ns = row.get("timestamp_ns")
        if phase == "gpu_compute_start":
            gpu_start = int(timestamp_ns)
        elif phase == "gpu_compute_end" and gpu_start is not None:
            gpu_end = int(timestamp_ns)
            idle_windows.append((gpu_end - gpu_start) / 1e6)
            gpu_start = None

    if not idle_windows:
        print("  Phase trace found, but no gpu_compute_start/gpu_compute_end pairs were extracted.")
        return None

    idle_csv = os.path.join(input_dir, "extracted_idle_windows.csv")
    with open(idle_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["window_idx", "duration_ms"])
        for index, duration_ms in enumerate(idle_windows):
            writer.writerow([index, f"{duration_ms:.4f}"])

    print(f"  Extracted {len(idle_windows)} idle windows from phase trace.")
    return analyze_idle_windows(input_dir, output_dir)


def analyze_idle_events(input_dir, output_dir, c6_threshold_us=600.0):
    """Analyze per-idle-event traces captured via ftrace."""
    print("\n--- Idle Event Trace Analysis ---")
    idle_path = os.path.join(input_dir, "idle_events.csv")
    data = load_csv(idle_path)
    if not data:
        print("  No idle event trace found.")
        return None

    events = []
    per_core = {}
    for row in data:
        duration_us = safe_float(row.get("duration_us"))
        timestamp_s = safe_float(row.get("timestamp_s"))
        cpu = row.get("cpu")
        state_name = row.get("state_name") or f"state{row.get('requested_state', 'unknown')}"
        if duration_us is None or timestamp_s is None or cpu is None:
            continue

        event = {
            "timestamp_s": timestamp_s,
            "cpu": cpu,
            "duration_us": duration_us,
            "requested_state": row.get("requested_state"),
            "state_name": state_name,
        }
        events.append(event)
        per_core.setdefault(cpu, []).append(event)

    if not events:
        print("  Idle event file exists but no complete events were parsed.")
        return None

    durations_us = [event["duration_us"] for event in events]
    count_above_threshold = sum(1 for duration in durations_us if duration >= c6_threshold_us)
    time_above_threshold = sum(duration for duration in durations_us if duration >= c6_threshold_us)
    total_idle_time_us = sum(durations_us)

    print(f"  Idle events: {len(events)}")
    print(f"  Mean duration: {statistics.mean(durations_us):.1f} us")
    print(f"  Median duration: {statistics.median(durations_us):.1f} us")
    print(f"  Fraction of idle count >= {c6_threshold_us:.0f} us: {count_above_threshold / len(events) * 100:.1f}%")
    if total_idle_time_us > 0:
        print(f"  Fraction of idle time >= {c6_threshold_us:.0f} us: {time_above_threshold / total_idle_time_us * 100:.1f}%")

    summary_csv = os.path.join(output_dir, "idle_event_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "cpu",
                "idle_events",
                "total_idle_us",
                "mean_duration_us",
                "median_duration_us",
                f"fraction_count_ge_{int(c6_threshold_us)}us",
                f"fraction_time_ge_{int(c6_threshold_us)}us",
            ]
        )
        for cpu, cpu_events in sorted(per_core.items(), key=lambda item: int(item[0])):
            cpu_durations = [event["duration_us"] for event in cpu_events]
            cpu_above = [duration for duration in cpu_durations if duration >= c6_threshold_us]
            writer.writerow(
                [
                    cpu,
                    len(cpu_events),
                    f"{sum(cpu_durations):.3f}",
                    f"{statistics.mean(cpu_durations):.3f}",
                    f"{statistics.median(cpu_durations):.3f}",
                    f"{len(cpu_above) / len(cpu_events):.6f}",
                    f"{sum(cpu_above) / sum(cpu_durations):.6f}" if sum(cpu_durations) > 0 else "",
                ]
            )
    print(f"  Summary CSV saved: {summary_csv}")

    if HAS_MATPLOTLIB:
        sorted_durations = sorted(durations_us)
        cdf = [(index + 1) / len(sorted_durations) for index in range(len(sorted_durations))]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.semilogx(sorted_durations, cdf, linewidth=1.2)
        ax.axvline(c6_threshold_us, color="red", linestyle="--", alpha=0.7, label=f"C6 threshold ({c6_threshold_us:.0f} us)")
        ax.set_xlabel("Idle event duration (us)")
        ax.set_ylabel("CDF")
        ax.set_title("Idle Event Duration CDF")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plot_path = os.path.join(output_dir, "idle_event_cdf.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Plot saved: {plot_path}")

    role_summary = None
    role_path = os.path.join(input_dir, "core_assignments.json")
    if os.path.exists(role_path):
        role_map = load_json(role_path) or {}
        grouped = {}
        for cpu, cpu_events in per_core.items():
            role = role_map.get(str(cpu), role_map.get(cpu, "unassigned"))
            grouped.setdefault(role, []).extend(cpu_events)
        role_summary = {}
        for role, role_events in grouped.items():
            role_durations = [event["duration_us"] for event in role_events]
            role_summary[role] = {
                "idle_events": len(role_events),
                "mean_duration_us": statistics.mean(role_durations),
                "fraction_count_ge_threshold": sum(1 for duration in role_durations if duration >= c6_threshold_us) / len(role_durations),
            }

    return {
        "events": events,
        "count": len(events),
        "mean_duration_us": statistics.mean(durations_us),
        "median_duration_us": statistics.median(durations_us),
        "fraction_count_ge_threshold": count_above_threshold / len(events),
        "fraction_time_ge_threshold": (time_above_threshold / total_idle_time_us) if total_idle_time_us > 0 else None,
        "c6_threshold_us": c6_threshold_us,
        "per_core": {
            cpu: {
                "count": len(cpu_events),
                "total_idle_us": sum(event["duration_us"] for event in cpu_events),
                "mean_duration_us": statistics.mean([event["duration_us"] for event in cpu_events]),
            }
            for cpu, cpu_events in per_core.items()
        },
        "role_summary": role_summary,
    }


def aggregate_cpuidle_state_totals(snapshot):
    totals = {}
    if not snapshot or "cpus" not in snapshot:
        return totals
    for cpu_data in snapshot["cpus"].values():
        for state in cpu_data.get("states", {}).values():
            state_name = state.get("name") or "unknown"
            entry = totals.setdefault(state_name, {"usage": 0, "time_us": 0})
            entry["usage"] += state.get("usage") or 0
            entry["time_us"] += state.get("time_us") or 0
    return totals


def analyze_cpuidle_snapshots(input_dir, idle_event_summary=None):
    """Compare before/after cpuidle snapshots and approximate request-vs-actual gaps."""
    print("\n--- cpuidle Snapshot Delta Analysis ---")
    before = load_json(os.path.join(input_dir, "cpuidle_before.json"))
    after = load_json(os.path.join(input_dir, "cpuidle_after.json"))
    if before is None or after is None:
        print("  cpuidle before/after snapshots not available.")
        return None

    before_totals = aggregate_cpuidle_state_totals(before)
    after_totals = aggregate_cpuidle_state_totals(after)
    deltas = {}
    for state_name in sorted(set(before_totals) | set(after_totals)):
        before_state = before_totals.get(state_name, {})
        after_state = after_totals.get(state_name, {})
        deltas[state_name] = {
            "usage_delta": (after_state.get("usage") or 0) - (before_state.get("usage") or 0),
            "time_delta_us": (after_state.get("time_us") or 0) - (before_state.get("time_us") or 0),
        }

    for state_name, delta in sorted(deltas.items(), key=lambda item: item[1]["time_delta_us"], reverse=True):
        print(
            f"  {state_name}: usage_delta={delta['usage_delta']} "
            f"time_delta_us={delta['time_delta_us']}"
        )

    request_vs_actual = {}
    if idle_event_summary:
        requested_by_state = {}
        for event in idle_event_summary["events"]:
            state_name = event["state_name"]
            entry = requested_by_state.setdefault(state_name, {"count": 0, "time_us": 0.0})
            entry["count"] += 1
            entry["time_us"] += event["duration_us"]

        for state_name, requested in requested_by_state.items():
            actual = deltas.get(state_name, {"usage_delta": 0, "time_delta_us": 0})
            request_vs_actual[state_name] = {
                "requested_count": requested["count"],
                "requested_time_us": requested["time_us"],
                "actual_entries": actual["usage_delta"],
                "actual_time_us": actual["time_delta_us"],
                "entry_gap": requested["count"] - actual["usage_delta"],
                "time_gap_us": requested["time_us"] - actual["time_delta_us"],
            }

        print("  Requested-vs-actual approximation:")
        for state_name, summary in request_vs_actual.items():
            print(
                f"    {state_name}: requested={summary['requested_count']} "
                f"actual_entries={summary['actual_entries']} "
                f"time_gap_us={summary['time_gap_us']:.1f}"
            )

    msr_state = load_json(os.path.join(input_dir, "msr_state.json"))
    return {
        "state_deltas": deltas,
        "request_vs_actual": request_vs_actual,
        "msr_state": msr_state,
    }


def analyze_sched_migration(input_dir, output_dir, idle_event_summary=None):
    """Analyze migration pressure and its relationship to short idle events."""
    print("\n--- Scheduler Migration Analysis ---")
    migrate_path = os.path.join(input_dir, "sched_migrate_events.csv")
    data = load_csv(migrate_path)
    if not data:
        print("  No migration trace found.")
        return None

    timestamps = [safe_float(row.get("timestamp_s")) for row in data]
    timestamps = [ts for ts in timestamps if ts is not None]
    if not timestamps:
        print("  Migration file exists but no timestamps were parsed.")
        return None

    duration_s = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0.0
    total_migrations = len(timestamps)
    migrations_per_s = total_migrations / duration_s if duration_s > 0 else None
    print(f"  Migrations: {total_migrations}")
    if migrations_per_s is not None:
        print(f"  Migration rate: {migrations_per_s:.2f} migrations/s")

    short_idle_corr = None
    if idle_event_summary:
        migration_times_by_cpu = {}
        for row in data:
            timestamp_s = safe_float(row.get("timestamp_s"))
            if timestamp_s is None:
                continue
            for cpu_key in [row.get("src_cpu"), row.get("dst_cpu")]:
                if cpu_key is None:
                    continue
                migration_times_by_cpu.setdefault(str(cpu_key), []).append(timestamp_s)
        for time_list in migration_times_by_cpu.values():
            time_list.sort()

        short_idle_events = [
            event for event in idle_event_summary["events"] if event["duration_us"] < 1000.0
        ]
        correlated = 0
        for event in short_idle_events:
            cpu = str(event["cpu"])
            event_time = event["timestamp_s"]
            times = migration_times_by_cpu.get(cpu, [])
            if not times:
                continue
            pos = bisect.bisect_left(times, event_time)
            neighbors = []
            if pos < len(times):
                neighbors.append(times[pos])
            if pos > 0:
                neighbors.append(times[pos - 1])
            if any(abs(neighbor - event_time) <= 0.001 for neighbor in neighbors):
                correlated += 1
        if short_idle_events:
            short_idle_corr = correlated / len(short_idle_events)
            print(f"  Short idle events within 1 ms of a migration on same CPU: {short_idle_corr * 100:.1f}%")

    if HAS_MATPLOTLIB:
        start_time = min(timestamps)
        rel_times = [timestamp - start_time for timestamp in timestamps]
        if rel_times:
            bin_count = max(1, int(max(rel_times)) + 1)
            bins = [0] * bin_count
            for timestamp in rel_times:
                bins[min(int(timestamp), bin_count - 1)] += 1

            fig, ax = plt.subplots(figsize=(12, 4))
            ax.bar(range(len(bins)), bins, width=0.9, alpha=0.8)
            ax.set_xlabel("Time since first migration event (s)")
            ax.set_ylabel("Migrations per 1 s bin")
            ax.set_title("Scheduler Migration Timeline")
            ax.grid(True, axis="y", alpha=0.3)
            plt.tight_layout()
            plot_path = os.path.join(output_dir, "migration_timeline.png")
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"  Plot saved: {plot_path}")

    return {
        "count": total_migrations,
        "duration_s": duration_s,
        "migrations_per_s": migrations_per_s,
        "short_idle_correlation": short_idle_corr,
    }


def analyze_gpu_cpu_timing(input_dir, output_dir, idle_event_summary=None):
    """Correlate GPU activity with CPU idle behavior and optional IRQ traces."""
    print("\n--- GPU/CPU Timing Correlation Analysis ---")
    gpu_data = load_csv(os.path.join(input_dir, "gpu_trace.csv"))
    if not gpu_data:
        print("  No GPU trace found.")
        return None

    gpu_prefixes = sorted(
        {
            key.split("_", 1)[0]
            for key in gpu_data[0].keys()
            if key.startswith("gpu") and key.endswith("_util_pct")
        }
    )
    if not gpu_prefixes:
        print("  GPU trace found, but no utilization columns were parsed.")
        return None

    gpu_means = []
    for prefix in gpu_prefixes:
        values = [safe_float(row.get(f"{prefix}_util_pct")) for row in gpu_data]
        values = [value for value in values if value is not None]
        gpu_means.append((prefix, statistics.mean(values) if values else 0.0))
    active_gpu = max(gpu_means, key=lambda item: item[1])[0]

    gpu_samples = []
    for row in gpu_data:
        timestamp_s = safe_float(row.get("timestamp_s"))
        util_pct = safe_float(row.get(f"{active_gpu}_util_pct"))
        if timestamp_s is None or util_pct is None:
            continue
        gpu_samples.append((timestamp_s, util_pct))
    if not gpu_samples:
        print("  No usable GPU samples for correlation.")
        return None

    intervals = [gpu_samples[index][0] - gpu_samples[index - 1][0] for index in range(1, len(gpu_samples))]
    intervals = [value for value in intervals if value > 0]
    bin_width_s = statistics.median(intervals) if intervals else 0.1
    start_time = gpu_samples[0][0]

    gpu_bins = {}
    for timestamp_s, util_pct in gpu_samples:
        bin_index = int((timestamp_s - start_time) / bin_width_s)
        entry = gpu_bins.setdefault(bin_index, {"util_values": [], "timestamp_s": timestamp_s})
        entry["util_values"].append(util_pct)

    idle_bins = {}
    if idle_event_summary:
        for event in idle_event_summary["events"]:
            bin_index = int((event["timestamp_s"] - start_time) / bin_width_s)
            idle_bins[bin_index] = idle_bins.get(bin_index, 0.0) + event["duration_us"]

    irq_data = load_csv(os.path.join(input_dir, "gpu_irq_events.csv"))
    irq_bins = {}
    for row in irq_data:
        timestamp_s = safe_float(row.get("timestamp_s"))
        if timestamp_s is None:
            continue
        bin_index = int((timestamp_s - start_time) / bin_width_s)
        irq_bins[bin_index] = irq_bins.get(bin_index, 0) + 1

    common_bins = sorted(gpu_bins.keys())
    gpu_series = [statistics.mean(gpu_bins[index]["util_values"]) for index in common_bins]
    idle_series = [idle_bins.get(index, 0.0) / 1000.0 for index in common_bins]
    irq_series = [irq_bins.get(index, 0) for index in common_bins]
    correlation = pearson_correlation(gpu_series, idle_series) if any(idle_series) else None

    if correlation is not None:
        print(f"  Correlation between GPU util and CPU idle-event time per bin: {correlation:.3f}")
    else:
        print("  Not enough aligned GPU/CPU data for a correlation coefficient.")

    if HAS_MATPLOTLIB and common_bins:
        x_values = [index * bin_width_s for index in common_bins]
        fig, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(x_values, gpu_series, color="green", linewidth=1.0, label="GPU util (%)")
        ax1.set_xlabel("Time since first GPU sample (s)")
        ax1.set_ylabel("GPU util (%)", color="green")
        ax1.tick_params(axis="y", labelcolor="green")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(x_values, idle_series, color="blue", linewidth=1.0, label="CPU idle event time (ms/bin)")
        ax2.set_ylabel("CPU idle event time (ms/bin)", color="blue")
        ax2.tick_params(axis="y", labelcolor="blue")

        if any(irq_series):
            ax2.plot(x_values, irq_series, color="orange", linewidth=0.8, alpha=0.7, label="GPU IRQ events/bin")

        plt.title("GPU/CPU Timing Relationship")
        plt.tight_layout()
        plot_path = os.path.join(output_dir, "gpu_cpu_correlation.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Plot saved: {plot_path}")

    return {
        "active_gpu": active_gpu,
        "bin_width_s": bin_width_s,
        "correlation_gpu_util_vs_idle_ms": correlation,
        "irq_events": sum(irq_series),
    }


def analyze_cache_events(input_dir, output_dir):
    """Analyze explicit perf event traces such as dirty/writeback counters."""
    print("\n--- Cache Event Analysis ---")
    cache_path = os.path.join(input_dir, "cache_events.csv")
    data = load_csv(cache_path)
    if not data:
        print("  No cache event trace found.")
        return None

    event_columns = [
        key for key in data[0].keys() if key not in {"timestamp_s", "elapsed_s"}
    ]
    if not event_columns:
        print("  Cache event file exists but contains no event columns.")
        return None

    metadata = load_json(os.path.join(input_dir, "cache_events_metadata.json")) or {}
    summary = {"supported_events": metadata.get("supported_events", []), "event_stats": {}}
    elapsed = [safe_float(row.get("elapsed_s")) for row in data]
    elapsed = [value for value in elapsed if value is not None]

    for column in event_columns:
        values = [safe_float(row.get(column)) for row in data]
        values = [value for value in values if value is not None]
        if not values:
            continue
        summary["event_stats"][column] = {
            "mean": statistics.mean(values),
            "max": max(values),
            "min": min(values),
        }
        print(
            f"  {column}: mean={summary['event_stats'][column]['mean']:.3f} "
            f"max={summary['event_stats'][column]['max']:.3f}"
        )

    if HAS_MATPLOTLIB and elapsed and summary["event_stats"]:
        fig, ax = plt.subplots(figsize=(12, 5))
        full_elapsed = [safe_float(row.get("elapsed_s", 0)) or 0.0 for row in data]
        for column in event_columns:
            values = [safe_float(row.get(column, 0)) or 0.0 for row in data]
            ax.plot(full_elapsed, values, linewidth=1.0, label=column)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("perf counter value")
        ax.set_title("Cache Event Timeline")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plot_path = os.path.join(output_dir, "cache_event_timeline.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"  Plot saved: {plot_path}")

    return summary


def generate_summary_report(
    input_dir,
    output_dir,
    rapl_summary,
    gpu_summary,
    cstate_summary,
    perf_summary,
    idle_summary,
    idle_event_summary,
    cpuidle_snapshot_summary,
    migration_summary,
    gpu_cpu_summary,
    cache_summary,
):
    """Generate a text summary report for quick handoff and writeup use."""
    print("\n--- Summary Report ---")
    report_path = os.path.join(output_dir, "profiling_summary.txt")

    meta = load_json(os.path.join(input_dir, "run_metadata.json")) or {}
    sys_info = load_json(os.path.join(input_dir, "system_info.json")) or {}

    lines = []
    lines.append("=" * 60)
    lines.append("18-742 CPU Profiling Summary Report")
    lines.append("=" * 60)

    train_duration = meta.get("train_duration_s")
    if isinstance(train_duration, (int, float)):
        lines.append(f"\nTraining duration: {train_duration:.1f}s")
    elif train_duration is not None:
        lines.append(f"\nTraining duration: {train_duration}")

    if sys_info:
        lines.append(f"CPU: {sys_info.get('cpu_model', 'N/A')}")
        lines.append(f"GPU: {sys_info.get('gpu', 'N/A')}")
        lines.append(f"Governor: {sys_info.get('governor', 'N/A')}")

    lines.append("\nSummary of collected characterization data:")

    if rapl_summary:
        lines.append(
            f"- RAPL: {rapl_summary['samples']} samples over {rapl_summary['duration_s']:.1f}s"
        )
        if rapl_summary["domains"]:
            top_domain = max(
                rapl_summary["domains"].items(),
                key=lambda item: item[1]["mean_w"],
            )
            lines.append(
                f"  Highest mean-power domain: {top_domain[0]} at {top_domain[1]['mean_w']:.2f} W"
            )
    else:
        lines.append("- RAPL: not available")

    if gpu_summary:
        lines.append(
            f"- GPU telemetry: {gpu_summary['samples']} samples over {gpu_summary['duration_s']:.1f}s"
        )
        if gpu_summary["gpus"]:
            busiest_gpu = max(
                gpu_summary["gpus"].items(),
                key=lambda item: (item[1]["mean_util_pct"] or 0.0),
            )
            mean_util = busiest_gpu[1]["mean_util_pct"]
            mean_power = busiest_gpu[1]["mean_power_w"]
            util_str = "N/A" if mean_util is None else f"{mean_util:.1f}%"
            power_str = "N/A" if mean_power is None else f"{mean_power:.2f} W"
            lines.append(
                f"  Busiest GPU: {busiest_gpu[0]} at {util_str} mean util and {power_str} mean power"
            )
    else:
        lines.append("- GPU telemetry: not available")

    if cstate_summary:
        lines.append(
            f"- C-state: average C0 = {cstate_summary['mean_c0_pct']:.1f}%, "
            f"average idle = {cstate_summary['mean_idle_pct']:.1f}%"
        )
        waste_value = cstate_summary.get("mean_idle_waste_c0_pct")
        if waste_value is not None:
            lines.append(f"  Average C0 during idle periods: {waste_value:.1f}%")
    else:
        lines.append("- C-state: not available")

    if perf_summary:
        if perf_summary["mode"] == "interval":
            lines.append(
                f"- perf TopDown: interval mode, {perf_summary.get('duration_s', 'N/A')}s duration, "
                f"{perf_summary.get('interval_s', 'N/A')}s interval"
            )
            dominant_metric = perf_summary.get("dominant_metric")
            if dominant_metric:
                mean_ratio = perf_summary["metric_summary"][dominant_metric]["mean_ratio"]
                lines.append(
                    f"  Dominant TopDown category: {dominant_metric} ({mean_ratio * 100:.1f}% average share)"
                )
        else:
            lines.append("- perf TopDown: summary mode")
    else:
        lines.append("- perf TopDown: not available")

    if idle_summary:
        lines.append(
            f"- Idle windows: {idle_summary['idle_windows']} windows, "
            f"mean = {idle_summary['mean_duration_ms']:.3f} ms"
        )
    else:
        lines.append("- Idle windows: not available")

    if idle_event_summary:
        lines.append(
            f"- Idle events: {idle_event_summary['count']} events, "
            f"mean = {idle_event_summary['mean_duration_us']:.1f} us"
        )
        lines.append(
            f"  Idle count >= {idle_event_summary['c6_threshold_us']:.0f} us: "
            f"{idle_event_summary['fraction_count_ge_threshold'] * 100:.1f}%"
        )
        if idle_event_summary.get("fraction_time_ge_threshold") is not None:
            lines.append(
                f"  Idle time >= {idle_event_summary['c6_threshold_us']:.0f} us: "
                f"{idle_event_summary['fraction_time_ge_threshold'] * 100:.1f}%"
            )
        if idle_event_summary.get("role_summary"):
            lines.append("  Worker-vs-freed-core summaries were generated from core_assignments.json.")
    else:
        lines.append("- Idle events: not available")

    if cpuidle_snapshot_summary:
        lines.append("- cpuidle snapshots: before/after state deltas available")
        if cpuidle_snapshot_summary.get("request_vs_actual"):
            lines.append("  Requested-vs-actual residency approximation computed from idle events and sysfs deltas")
        msr_state = cpuidle_snapshot_summary.get("msr_state") or {}
        pkg_cst = (msr_state.get("pkg_cst_config_control") or {})
        if pkg_cst:
            lines.append(
                f"  MSR_PKG_CST_CONFIG_CONTROL: {pkg_cst.get('raw_hex', 'N/A')} "
                f"(C1 auto-demotion={pkg_cst.get('c1_auto_demotion')}, "
                f"C3 auto-demotion={pkg_cst.get('c3_auto_demotion')})"
            )
    else:
        lines.append("- cpuidle snapshots: not available")

    if migration_summary:
        if migration_summary.get("migrations_per_s") is not None:
            lines.append(
                f"- Migrations: {migration_summary['count']} total, "
                f"{migration_summary['migrations_per_s']:.2f}/s"
            )
        else:
            lines.append(f"- Migrations: {migration_summary['count']} total")
        if migration_summary.get("short_idle_correlation") is not None:
            lines.append(
                f"  Short idle events near migrations: "
                f"{migration_summary['short_idle_correlation'] * 100:.1f}%"
            )
    else:
        lines.append("- Migrations: not available")

    if cache_summary:
        lines.append(
            f"- Cache events: {len(cache_summary.get('event_stats', {}))} event streams analyzed"
        )
    else:
        lines.append("- Cache events: not available")

    if gpu_cpu_summary:
        corr = gpu_cpu_summary.get("correlation_gpu_util_vs_idle_ms")
        if corr is not None:
            lines.append(
                f"- GPU/CPU timing: correlation between GPU util and CPU idle-event time = {corr:.3f}"
            )
        else:
            lines.append("- GPU/CPU timing: aligned traces available, but correlation was inconclusive")
    else:
        lines.append("- GPU/CPU timing: not available")

    lines.append("\nThis report is intended to answer:")
    lines.append("  1. How much CPU power and energy is consumed during training?")
    lines.append("  2. How active is the CPU versus how often can it become idle?")
    lines.append("  3. Which CPU bottleneck category dominates in perf TopDown?")
    lines.append("  4. Are the idle windows predictable enough for a lightweight predictor?")
    lines.append("  5. How much of the idle opportunity exceeds the C6 target residency?")
    lines.append("  6. Is migration pressure correlated with short idle events?")
    lines.append("  7. How does GPU activity line up with CPU idle behavior?")

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Report saved: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze ML training profiling results")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing profiling data",
    )
    parser.add_argument(
        "--phase_trace",
        type=str,
        default=None,
        help="Optional path to phase trace CSV",
    )
    parser.add_argument(
        "--c6_threshold_us",
        type=float,
        default=600.0,
        help="C6 opportunity threshold in microseconds for idle-event analysis",
    )
    args = parser.parse_args()

    input_dir = args.input
    output_dir = os.path.join(input_dir, "analysis")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(input_dir):
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    print(f"Analyzing profiling data from: {input_dir}")
    print(f"Saving analysis to: {output_dir}")

    rapl_summary = analyze_rapl(input_dir, output_dir)
    gpu_summary = analyze_gpu(input_dir, output_dir)
    cstate_summary = analyze_cstate(input_dir, output_dir)
    perf_summary = analyze_perf(input_dir, output_dir)
    idle_summary = analyze_idle_windows(input_dir, output_dir, args.phase_trace)
    idle_event_summary = analyze_idle_events(input_dir, output_dir, args.c6_threshold_us)
    cpuidle_snapshot_summary = analyze_cpuidle_snapshots(input_dir, idle_event_summary)
    migration_summary = analyze_sched_migration(input_dir, output_dir, idle_event_summary)
    gpu_cpu_summary = analyze_gpu_cpu_timing(input_dir, output_dir, idle_event_summary)
    cache_summary = analyze_cache_events(input_dir, output_dir)
    generate_summary_report(
        input_dir,
        output_dir,
        rapl_summary,
        gpu_summary,
        cstate_summary,
        perf_summary,
        idle_summary,
        idle_event_summary,
        cpuidle_snapshot_summary,
        migration_summary,
        gpu_cpu_summary,
        cache_summary,
    )

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print(f"All outputs in: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
