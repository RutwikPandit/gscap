#!/usr/bin/env python3
"""
preflight_check.py - Verify profiling prerequisites on Intel x86 systems.

This check distinguishes between required capabilities and optional collectors
so the toolkit can degrade gracefully on nodes that are missing trace-cmd,
rdmsr, NVML, or specific perf events.
"""

import glob
import os
import shutil
import subprocess
import sys


DEFAULT_CACHE_EVENTS = [
    "l2_rqsts.all_rfo",
    "l2_lines_out.demand_dirty",
]


def emit(status, name, detail=""):
    prefix = f"[{status}] {name}"
    if detail:
        prefix += f" - {detail}"
    print(prefix)


def check(required, name, passed, detail=""):
    emit("PASS" if passed else ("FAIL" if required else "WARN"), name, detail)
    return passed or not required


def run_cmd(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        class Result:
            returncode = 1
            stdout = ""
            stderr = str(exc)
        return Result()


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def get_tracefs_events_dir():
    for candidate in [
        "/sys/kernel/tracing/events",
        "/sys/kernel/debug/tracing/events",
    ]:
        if os.path.isdir(candidate):
            return candidate
    return None


def trace_event_available(event_name):
    events_dir = get_tracefs_events_dir()
    if not events_dir:
        return False
    path = os.path.join(events_dir, *event_name.split(":"), "enable")
    return os.path.exists(path)


def perf_event_supported(event_name):
    result = run_cmd(["perf", "stat", "-e", event_name, "--", "sleep", "0.01"])
    stderr_text = result.stderr.lower()
    if result.returncode != 0 and (
        "not supported" in stderr_text
        or "unknown event" in stderr_text
        or "unknown tracepoint" in stderr_text
    ):
        return False, result.stderr.strip() or result.stdout.strip()
    return result.returncode == 0, result.stderr.strip() or "supported"


def main():
    print("=" * 60)
    print("18-742 Profiling Toolkit - Pre-flight Check")
    print("=" * 60)

    all_required_ok = True

    cpu_model = ""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except FileNotFoundError:
        pass
    all_required_ok &= check(
        True,
        "Intel CPU detected",
        "Intel" in cpu_model or "intel" in cpu_model,
        cpu_model if cpu_model else "Could not read /proc/cpuinfo",
    )

    rapl_paths = glob.glob("/sys/class/powercap/intel-rapl:0/energy_uj")
    all_required_ok &= check(
        True,
        "RAPL sysfs available",
        bool(rapl_paths),
        f"Found {len(rapl_paths)} package(s)" if rapl_paths else "No intel-rapl package counters found",
    )
    if rapl_paths:
        value = read_text(rapl_paths[0])
        all_required_ok &= check(True, "RAPL readable", value is not None, f"energy_uj={value}" if value else "")

    domain_names = []
    for name_path in glob.glob("/sys/class/powercap/intel-rapl:0:*/name"):
        value = read_text(name_path)
        if value:
            domain_names.append(value)
    check(False, "RAPL domains", bool(domain_names), ", ".join(domain_names) if domain_names else "No sub-domains found")

    perf_result = run_cmd(["perf", "version"])
    all_required_ok &= check(
        True,
        "perf available",
        perf_result.returncode == 0,
        perf_result.stdout.strip() or perf_result.stderr.strip(),
    )

    paranoid_value = read_text("/proc/sys/kernel/perf_event_paranoid")
    paranoid_int = None
    try:
        paranoid_int = int(paranoid_value) if paranoid_value is not None else None
    except ValueError:
        paranoid_int = None
    all_required_ok &= check(
        True,
        "perf_event_paranoid",
        paranoid_int is not None and paranoid_int <= 0,
        (
            f"Value={paranoid_int}"
            if paranoid_int is not None and paranoid_int <= 0
            else f"Value={paranoid_value} - need <= 0 for system-wide perf"
        ),
    )

    topdown_result = run_cmd(["perf", "stat", "-M", "TopdownL1", "--", "sleep", "0.1"], timeout=10)
    topdown_ok = (
        "retiring" in topdown_result.stderr.lower()
        or "backend" in topdown_result.stderr.lower()
        or topdown_result.returncode == 0
    )
    check(
        False,
        "perf TopDown L1 metrics",
        topdown_ok,
        "Supported" if topdown_ok else "Unavailable on this microarchitecture; raw perf event fallback still works",
    )

    cstate_path = "/sys/devices/system/cpu/cpu0/cpuidle"
    cstates = []
    if os.path.isdir(cstate_path):
        for state_dir in sorted(glob.glob(os.path.join(cstate_path, "state*"))):
            name = read_text(os.path.join(state_dir, "name"))
            time_us = read_text(os.path.join(state_dir, "time"))
            if name:
                cstates.append(f"{name}({time_us}us)")
    all_required_ok &= check(
        True,
        "C-state sysfs",
        bool(cstates),
        f"States: {', '.join(cstates)}" if cstates else "No cpuidle states found",
    )
    check(False, "Deep C-state (C6) available", any("C6" in state for state in cstates), "C6 found" if any("C6" in state for state in cstates) else "No C6 state discovered")

    msr_device_present = os.path.exists("/dev/cpu/0/msr")
    check(False, "MSR device", msr_device_present, "Available" if msr_device_present else "Missing /dev/cpu/0/msr")
    rdmsr_path = shutil.which("rdmsr")
    check(False, "rdmsr / msr-tools", rdmsr_path is not None, rdmsr_path or "rdmsr not found")

    governor = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    check(True, "CPU governor", governor is not None, f"Current: {governor}" if governor else "Could not read scaling_governor")
    available_governors = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors")
    if available_governors:
        print(f"  Available governors: {available_governors}")

    cpuidle_governor = read_text("/sys/devices/system/cpu/cpuidle/current_governor_ro") or read_text("/sys/devices/system/cpu/cpuidle/current_governor")
    cpuidle_driver = read_text("/sys/devices/system/cpu/cpuidle/current_driver")
    check(False, "cpuidle governor", cpuidle_governor is not None, cpuidle_governor or "Unknown")
    check(False, "cpuidle driver", cpuidle_driver is not None, cpuidle_driver or "Unknown")

    trace_cmd_path = shutil.which("trace-cmd")
    check(False, "trace-cmd", trace_cmd_path is not None, trace_cmd_path or "trace-cmd not found")
    for event_name in [
        "power:cpu_idle",
        "power:cpu_frequency",
        "sched:sched_migrate_task",
        "irq:irq_handler_entry",
        "irq:irq_handler_exit",
    ]:
        check(False, f"ftrace event {event_name}", trace_event_available(event_name), "available" if trace_event_available(event_name) else "missing")

    for event_name in DEFAULT_CACHE_EVENTS:
        supported, detail = perf_event_supported(event_name)
        check(False, f"perf event {event_name}", supported, detail)

    nvml_result = run_cmd([sys.executable, "-c", "import pynvml; print('ok')"])
    nvml_ok = nvml_result.returncode == 0
    nvidia_smi_ok = shutil.which("nvidia-smi") is not None
    check(False, "NVML Python bindings", nvml_ok, nvml_result.stdout.strip() or nvml_result.stderr.strip() or "Unavailable")
    check(True, "nvidia-smi", nvidia_smi_ok, shutil.which("nvidia-smi") or "nvidia-smi not found")

    gpu_result = run_cmd(
        ["nvidia-smi", "--query-gpu=name,power.draw", "--format=csv,noheader"],
        timeout=10,
    )
    all_required_ok &= check(
        True,
        "NVIDIA GPU",
        gpu_result.returncode == 0,
        gpu_result.stdout.strip() if gpu_result.returncode == 0 else gpu_result.stderr.strip(),
    )

    print("=" * 60)
    if all_required_ok:
        print("All required checks passed - ready to profile.")
    else:
        print("Some required checks failed - address FAIL items above before profiling.")
    print("WARN items indicate reduced optional coverage, not a hard block.")
    print("=" * 60)
    return 0 if all_required_ok else 1


if __name__ == "__main__":
    sys.exit(main())
