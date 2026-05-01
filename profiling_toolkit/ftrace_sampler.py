#!/usr/bin/env python3
"""
ftrace_sampler.py - Best-effort trace-cmd wrapper for idle and scheduler events.

Records selected tracepoints, then normalizes them into analysis-friendly CSVs.
This script is designed to be launched in the background and stopped with SIGINT.
"""

import argparse
import csv
import glob
import os
import re
import signal
import subprocess
import time


TRACE_LINE_RE = re.compile(
    r"^\s*(?P<comm>.+?)-(?P<pid>\d+)\s+\[(?P<cpu>\d+)\].*?"
    r"(?P<timestamp>\d+\.\d+):\s+(?P<event>[A-Za-z0-9_:]+):\s+(?P<body>.*)$"
)


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def discover_state_names():
    mapping = {}
    for state_dir in sorted(glob.glob("/sys/devices/system/cpu/cpu0/cpuidle/state*")):
        state_name = os.path.basename(state_dir)
        index = safe_int(state_name.replace("state", ""))
        if index is None:
            continue
        try:
            with open(os.path.join(state_dir, "name")) as f:
                mapping[index] = f.read().strip()
        except OSError:
            pass
    return mapping


def canonical_event_name(raw_event):
    return raw_event.split(":")[-1]


def parse_trace_report(report_path, output_dir, gpu_irq_filter=None):
    state_names = discover_state_names()
    pending_idle = {}
    irq_names = {}

    idle_rows = []
    freq_rows = []
    migrate_rows = []
    irq_rows = []

    with open(report_path) as f:
        for line in f:
            match = TRACE_LINE_RE.match(line)
            if not match:
                continue

            timestamp_s = float(match.group("timestamp"))
            cpu = safe_int(match.group("cpu"))
            event_name = canonical_event_name(match.group("event"))
            body = match.group("body")

            if event_name == "cpu_idle":
                state_match = re.search(r"state=(\-?\d+|4294967295)", body)
                if state_match is None or cpu is None:
                    continue
                state_raw = state_match.group(1)
                state_value = -1 if state_raw == "4294967295" else safe_int(state_raw)
                if state_value is None:
                    continue

                if state_value >= 0:
                    pending_idle[cpu] = {
                        "timestamp_s": timestamp_s,
                        "requested_state": state_value,
                        "state_name": state_names.get(state_value, f"state{state_value}"),
                    }
                else:
                    start = pending_idle.pop(cpu, None)
                    if start is None:
                        continue
                    duration_us = max(0.0, (timestamp_s - start["timestamp_s"]) * 1e6)
                    idle_rows.append(
                        {
                            "timestamp_s": f"{start['timestamp_s']:.6f}",
                            "cpu": cpu,
                            "event": "idle_complete",
                            "requested_state": start["requested_state"],
                            "duration_us": f"{duration_us:.3f}",
                            "state_name": start["state_name"],
                        }
                    )

            elif event_name == "cpu_frequency":
                freq_match = re.search(r"state=(\d+)", body)
                if freq_match is None or cpu is None:
                    continue
                freq_rows.append(
                    {
                        "timestamp_s": f"{timestamp_s:.6f}",
                        "cpu": cpu,
                        "freq_khz": freq_match.group(1),
                    }
                )

            elif event_name == "sched_migrate_task":
                pid_match = re.search(r"\bpid=(\d+)", body)
                comm_match = re.search(r"\bcomm=([^\s]+)", body)
                src_match = re.search(r"\borig_cpu=(\d+)", body)
                if src_match is None:
                    src_match = re.search(r"\bsrc_cpu=(\d+)", body)
                dst_match = re.search(r"\bdest_cpu=(\d+)", body)
                if dst_match is None:
                    dst_match = re.search(r"\bdst_cpu=(\d+)", body)
                if pid_match and src_match and dst_match:
                    migrate_rows.append(
                        {
                            "timestamp_s": f"{timestamp_s:.6f}",
                            "pid": pid_match.group(1),
                            "comm": comm_match.group(1) if comm_match else "",
                            "src_cpu": src_match.group(1),
                            "dst_cpu": dst_match.group(1),
                        }
                    )

            elif event_name in {"irq_handler_entry", "irq_handler_exit"}:
                irq_match = re.search(r"\birq=(\d+)", body)
                if irq_match is None:
                    continue
                irq_number = irq_match.group(1)
                irq_name = ""
                if event_name == "irq_handler_entry":
                    name_match = re.search(r"\bname=(.+)$", body)
                    irq_name = name_match.group(1).strip() if name_match else ""
                    irq_names[irq_number] = irq_name
                else:
                    irq_name = irq_names.get(irq_number, "")

                if gpu_irq_filter:
                    filter_str = gpu_irq_filter.strip().lower()
                    if not (
                        irq_number == gpu_irq_filter.strip()
                        or filter_str in irq_name.lower()
                    ):
                        continue

                irq_rows.append(
                    {
                        "timestamp_s": f"{timestamp_s:.6f}",
                        "irq": irq_number,
                        "irq_name": irq_name,
                        "event": "entry" if event_name.endswith("entry") else "exit",
                    }
                )

    write_csv(
        os.path.join(output_dir, "idle_events.csv"),
        ["timestamp_s", "cpu", "event", "requested_state", "duration_us", "state_name"],
        idle_rows,
    )
    write_csv(
        os.path.join(output_dir, "cpu_frequency_events.csv"),
        ["timestamp_s", "cpu", "freq_khz"],
        freq_rows,
    )
    if migrate_rows:
        write_csv(
            os.path.join(output_dir, "sched_migrate_events.csv"),
            ["timestamp_s", "pid", "comm", "src_cpu", "dst_cpu"],
            migrate_rows,
        )
    if irq_rows:
        write_csv(
            os.path.join(output_dir, "gpu_irq_events.csv"),
            ["timestamp_s", "irq", "irq_name", "event"],
            irq_rows,
        )

    return {
        "idle_events": len(idle_rows),
        "cpu_frequency_events": len(freq_rows),
        "sched_migrate_events": len(migrate_rows),
        "gpu_irq_events": len(irq_rows),
    }


def write_csv(path, headers, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="trace-cmd sampler for idle and scheduler events")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for raw trace and CSV outputs")
    parser.add_argument("--duration", type=float, default=None, help="Optional duration in seconds")
    parser.add_argument("--trace_idle_events", action="store_true", help="Record power:cpu_idle")
    parser.add_argument("--trace_cpu_frequency", action="store_true", help="Record power:cpu_frequency")
    parser.add_argument("--trace_sched_migrate", action="store_true", help="Record sched:sched_migrate_task")
    parser.add_argument("--trace_gpu_irq", action="store_true", help="Record irq handler entry/exit")
    parser.add_argument("--gpu_irq_filter", type=str, default=None, help="Optional IRQ number or name substring")
    parser.add_argument(
        "--parse_report",
        type=str,
        default=None,
        help="Parse an existing trace-cmd report file into CSV outputs and exit",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    raw_trace_path = os.path.join(args.output_dir, "ftrace_trace.dat")
    report_path = os.path.join(args.output_dir, "ftrace_report.txt")

    if args.parse_report:
        print(parse_trace_report(args.parse_report, args.output_dir, gpu_irq_filter=args.gpu_irq_filter))
        return

    events = []
    if args.trace_idle_events:
        events.append("power:cpu_idle")
    if args.trace_cpu_frequency:
        events.append("power:cpu_frequency")
    if args.trace_sched_migrate:
        events.append("sched:sched_migrate_task")
    if args.trace_gpu_irq:
        events.extend(["irq:irq_handler_entry", "irq:irq_handler_exit"])

    if not events:
        raise SystemExit("No trace events requested")

    running = True

    def handle_signal(sig, frame):
        del sig, frame
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    start_cmd = ["trace-cmd", "start", "-b", "16384"]
    for event_name in events:
        start_cmd.extend(["-e", event_name])

    start_result = subprocess.run(
        start_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if start_result.returncode != 0:
        raise SystemExit("trace-cmd start failed")

    start_time = time.time()
    try:
        while running:
            if args.duration is not None and (time.time() - start_time) >= args.duration:
                break
            time.sleep(0.1)
    finally:
        subprocess.run(["trace-cmd", "stop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run(
            ["trace-cmd", "extract", "-o", raw_trace_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        subprocess.run(["trace-cmd", "reset"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    with open(report_path, "w") as report_file:
        subprocess.run(
            ["trace-cmd", "report", "-i", raw_trace_path],
            stdout=report_file,
            stderr=subprocess.STDOUT,
            check=False,
        )

    print(parse_trace_report(report_path, args.output_dir, gpu_irq_filter=args.gpu_irq_filter))


if __name__ == "__main__":
    main()
