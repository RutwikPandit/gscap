#!/usr/bin/env python3
"""
state_snapshot.py - Capture cpuidle, cpufreq, and MSR-related system state.

This is a best-effort snapshot helper for experiment runs. It is intended to
be called before and after a workload so analysis can compare requested idle
behavior against aggregate residency deltas.
"""

import argparse
import glob
import json
import os
import subprocess
import time


MSR_PKG_CST_CONFIG_CONTROL = "0xE2"


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def detect_cpus():
    cpus = []
    for cpu_dir in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*")):
        cpu_name = os.path.basename(cpu_dir)
        cpu_id = safe_int(cpu_name.replace("cpu", ""))
        if cpu_id is None:
            continue
        online_path = os.path.join(cpu_dir, "online")
        if not os.path.exists(online_path):
            cpus.append(cpu_id)
            continue
        if read_text(online_path) == "1":
            cpus.append(cpu_id)
    return cpus


def read_cpuidle_snapshot(cpus=None):
    cpus = cpus or detect_cpus()
    snapshot = {}
    for cpu in cpus:
        cpu_dir = f"/sys/devices/system/cpu/cpu{cpu}"
        cpuidle_dir = os.path.join(cpu_dir, "cpuidle")
        cpu_entry = {
            "cpufreq": {
                "governor": read_text(os.path.join(cpu_dir, "cpufreq", "scaling_governor")),
                "cur_freq_khz": safe_int(read_text(os.path.join(cpu_dir, "cpufreq", "scaling_cur_freq"))),
                "min_freq_khz": safe_int(read_text(os.path.join(cpu_dir, "cpufreq", "scaling_min_freq"))),
                "max_freq_khz": safe_int(read_text(os.path.join(cpu_dir, "cpufreq", "scaling_max_freq"))),
            },
            "states": {},
        }

        if os.path.isdir(cpuidle_dir):
            for state_dir in sorted(glob.glob(os.path.join(cpuidle_dir, "state*"))):
                state_index = os.path.basename(state_dir)
                cpu_entry["states"][state_index] = {
                    "name": read_text(os.path.join(state_dir, "name")),
                    "desc": read_text(os.path.join(state_dir, "desc")),
                    "latency_us": safe_int(read_text(os.path.join(state_dir, "latency"))),
                    "disable": safe_int(read_text(os.path.join(state_dir, "disable"))),
                    "usage": safe_int(read_text(os.path.join(state_dir, "usage"))),
                    "time_us": safe_int(read_text(os.path.join(state_dir, "time"))),
                }

        snapshot[f"cpu{cpu}"] = cpu_entry
    return snapshot


def decode_pkg_cst_config(raw_hex):
    decoded = {"raw_hex": raw_hex}
    raw_value = None
    if raw_hex:
        try:
            raw_value = int(raw_hex, 16)
        except ValueError:
            raw_value = None
    if raw_value is not None:
        decoded["raw_value"] = raw_value
        decoded["c1_auto_demotion"] = bool(raw_value & (1 << 25))
        decoded["c3_auto_demotion"] = bool(raw_value & (1 << 26))
        decoded["pkg_c_state_limit"] = raw_value & 0xF
    return decoded


def read_msr_state():
    msr_data = {
        "rdmsr_available": False,
        "msr_device_present": os.path.exists("/dev/cpu/0/msr"),
        "register": MSR_PKG_CST_CONFIG_CONTROL,
        "pkg_cst_config_control": None,
    }

    try:
        result = subprocess.run(
            ["rdmsr", "-p", "0", MSR_PKG_CST_CONFIG_CONTROL],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            raw_hex = result.stdout.strip()
            msr_data["rdmsr_available"] = True
            msr_data["pkg_cst_config_control"] = decode_pkg_cst_config(raw_hex)
        else:
            msr_data["rdmsr_error"] = result.stderr.strip() or result.stdout.strip()
    except FileNotFoundError:
        msr_data["rdmsr_error"] = "rdmsr not found"
    except Exception as exc:
        msr_data["rdmsr_error"] = str(exc)

    return msr_data


def build_snapshot(label, cpus=None):
    return {
        "label": label,
        "timestamp_s": time.time(),
        "kernel_cmdline": read_text("/proc/cmdline"),
        "cpuidle_governor": read_text("/sys/devices/system/cpu/cpuidle/current_governor_ro")
        or read_text("/sys/devices/system/cpu/cpuidle/current_governor"),
        "cpuidle_driver": read_text("/sys/devices/system/cpu/cpuidle/current_driver"),
        "cpufreq_driver": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver"),
        "cpus": read_cpuidle_snapshot(cpus),
    }


def main():
    parser = argparse.ArgumentParser(description="Capture cpuidle and MSR state snapshots")
    parser.add_argument("--output", type=str, required=True, help="Snapshot JSON output path")
    parser.add_argument("--label", type=str, default="snapshot", help="Label to store in the JSON")
    parser.add_argument(
        "--msr_output",
        type=str,
        default=None,
        help="Optional JSON output path for MSR/governor state",
    )
    parser.add_argument("--cores", type=str, default=None, help="Optional comma-separated CPU list")
    args = parser.parse_args()

    cpus = None
    if args.cores:
        cpus = [int(part) for part in args.cores.split(",") if part.strip()]

    snapshot = build_snapshot(args.label, cpus)
    with open(args.output, "w") as f:
        json.dump(snapshot, f, indent=2)

    if args.msr_output:
        msr_state = {
            "label": args.label,
            "timestamp_s": time.time(),
            "kernel_cmdline": snapshot["kernel_cmdline"],
            "cpuidle_governor": snapshot["cpuidle_governor"],
            "cpuidle_driver": snapshot["cpuidle_driver"],
            "cpufreq_driver": snapshot["cpufreq_driver"],
        }
        msr_state.update(read_msr_state())
        with open(args.msr_output, "w") as f:
            json.dump(msr_state, f, indent=2)


if __name__ == "__main__":
    main()
