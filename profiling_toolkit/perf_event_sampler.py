#!/usr/bin/env python3
"""
perf_event_sampler.py - Generic interval-based perf event sampler.

This wraps `perf stat -I` for explicit event lists and normalizes the output
into a wide CSV that is easier to analyze than raw perf text.
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time


DELIMITER = ";"


def safe_float(value):
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def sanitize_event_name(event_name):
    return re.sub(r"[^A-Za-z0-9]+", "_", event_name).strip("_")


def event_supported(event_name):
    try:
        result = subprocess.run(
            ["perf", "stat", "-e", event_name, "--", "sleep", "0.01"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return False, "perf not found"
    except Exception as exc:
        return False, str(exc)

    stderr_text = result.stderr.lower()
    if result.returncode != 0:
        if "not supported" in stderr_text or "unknown tracepoint" in stderr_text or "unknown event" in stderr_text:
            return False, result.stderr.strip() or result.stdout.strip()
        if "permission" in stderr_text:
            return False, result.stderr.strip()
    return result.returncode == 0, result.stderr.strip() or "supported"


def parse_perf_raw(raw_path, supported_events):
    samples = {}
    with open(raw_path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = [part.strip() for part in line.rstrip().split(DELIMITER)]
            if len(parts) < 3:
                continue

            timestamp_s = safe_float(parts[0])
            value = safe_float(parts[1])
            if timestamp_s is None or value is None:
                continue

            event_name = None
            for part in parts[2:]:
                if part in supported_events:
                    event_name = part
                    break
            if event_name is None:
                continue

            samples.setdefault(timestamp_s, {})[event_name] = value

    ordered_timestamps = sorted(samples.keys())
    return ordered_timestamps, samples


def write_cache_csv(output_path, ordered_timestamps, samples, supported_events):
    headers = ["timestamp_s", "elapsed_s"]
    event_columns = {event_name: sanitize_event_name(event_name) for event_name in supported_events}
    headers.extend(event_columns[event_name] for event_name in supported_events)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        if not ordered_timestamps:
            return
        start_time = ordered_timestamps[0]
        for timestamp_s in ordered_timestamps:
            row = [f"{timestamp_s:.6f}", f"{timestamp_s - start_time:.6f}"]
            sample = samples[timestamp_s]
            for event_name in supported_events:
                value = sample.get(event_name)
                row.append("" if value is None else f"{value:.6f}")
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Interval perf sampler for explicit events")
    parser.add_argument("--events", type=str, required=True, help="Comma-separated perf event list")
    parser.add_argument("--interval_ms", type=float, default=100.0, help="Sampling interval in ms")
    parser.add_argument("--duration", type=float, default=None, help="Optional duration in seconds")
    parser.add_argument("--output", type=str, default="cache_events.csv", help="Output CSV path")
    parser.add_argument(
        "--metadata_output",
        type=str,
        default=None,
        help="Optional JSON output path for supported/unsupported event metadata",
    )
    args = parser.parse_args()

    requested_events = [event.strip() for event in args.events.split(",") if event.strip()]
    supported_events = []
    unsupported_events = {}
    for event_name in requested_events:
        supported, detail = event_supported(event_name)
        if supported:
            supported_events.append(event_name)
        else:
            unsupported_events[event_name] = detail

    raw_path = os.path.splitext(args.output)[0] + "_raw.txt"
    metadata = {
        "requested_events": requested_events,
        "supported_events": supported_events,
        "unsupported_events": unsupported_events,
        "interval_ms": args.interval_ms,
        "duration_s": args.duration,
        "raw_path": raw_path,
    }

    if not supported_events:
        write_cache_csv(args.output, [], {}, [])
        metadata["returncode"] = 0
        if args.metadata_output:
            with open(args.metadata_output, "w") as f:
                json.dump(metadata, f, indent=2)
        return

    cmd = [
        "perf",
        "stat",
        "-x",
        DELIMITER,
        "-I",
        str(int(args.interval_ms)),
        "-e",
        ",".join(supported_events),
        "-a",
    ]

    with open(raw_path, "w") as raw_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=raw_file)

        running = True

        def handle_signal(sig, frame):
            del sig, frame
            nonlocal running
            running = False

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        start_time = time.time()
        try:
            while running:
                if args.duration is not None and (time.time() - start_time) >= args.duration:
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.1)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    ordered_timestamps, samples = parse_perf_raw(raw_path, supported_events)
    write_cache_csv(args.output, ordered_timestamps, samples, supported_events)

    metadata["returncode"] = proc.returncode
    metadata["parsed_intervals"] = len(ordered_timestamps)
    if args.metadata_output:
        with open(args.metadata_output, "w") as f:
            json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
