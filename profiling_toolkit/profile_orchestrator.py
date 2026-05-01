#!/usr/bin/env python3
"""
profile_orchestrator.py - Runs profilers simultaneously during training.

This preserves the existing workflow while adding best-effort optional
collectors needed for the richer experiment plan:
  - RAPL power
  - GPU telemetry
  - coarse C-state polling
  - system-wide perf TopDown
  - high-resolution ftrace idle/frequency/migration/IRQ events
  - cache-dirtiness perf events
  - before/after cpuidle and MSR snapshots
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time


DEFAULT_CACHE_EVENTS = "l2_rqsts.all_rfo,l2_lines_out.demand_dirty"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def run_shell_capture(cmd, timeout=10):
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return result.stdout.strip() or result.stderr.strip()
    except Exception as exc:
        return f"N/A ({exc})"


def command_available(name):
    return shutil.which(name) is not None


def python_module_available(module_name):
    result = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def trace_events_dir():
    for candidate in [
        "/sys/kernel/tracing/events",
        "/sys/kernel/debug/tracing/events",
    ]:
        if os.path.isdir(candidate):
            return candidate
    return None


def trace_event_available(event_name):
    base = trace_events_dir()
    if base is None:
        return False
    return os.path.exists(os.path.join(base, *event_name.split(":"), "enable"))


def probe_perf_event(event_name):
    try:
        result = subprocess.run(
            ["perf", "stat", "-e", event_name, "--", "sleep", "0.01"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception as exc:
        return False, str(exc)

    stderr_text = result.stderr.lower()
    if result.returncode != 0 and (
        "not supported" in stderr_text
        or "unknown event" in stderr_text
        or "unknown tracepoint" in stderr_text
    ):
        return False, result.stderr.strip() or result.stdout.strip()
    return result.returncode == 0, result.stderr.strip() or "supported"


def collect_capabilities(args):
    requested_cache_events = [event.strip() for event in args.cache_events.split(",") if event.strip()]
    supported_cache_events = []
    unsupported_cache_events = {}
    if command_available("perf"):
        for event_name in requested_cache_events:
            supported, detail = probe_perf_event(event_name)
            if supported:
                supported_cache_events.append(event_name)
            else:
                unsupported_cache_events[event_name] = detail
    else:
        for event_name in requested_cache_events:
            unsupported_cache_events[event_name] = "perf not found"

    capabilities = {
        "commands": {
            "perf": command_available("perf"),
            "trace-cmd": command_available("trace-cmd"),
            "rdmsr": command_available("rdmsr"),
            "nvidia-smi": command_available("nvidia-smi"),
        },
        "python_modules": {
            "pynvml": python_module_available("pynvml"),
        },
        "trace_events": {
            "power:cpu_idle": trace_event_available("power:cpu_idle"),
            "power:cpu_frequency": trace_event_available("power:cpu_frequency"),
            "sched:sched_migrate_task": trace_event_available("sched:sched_migrate_task"),
            "irq:irq_handler_entry": trace_event_available("irq:irq_handler_entry"),
            "irq:irq_handler_exit": trace_event_available("irq:irq_handler_exit"),
        },
        "cache_events": {
            "requested": requested_cache_events,
            "supported": supported_cache_events,
            "unsupported": unsupported_cache_events,
        },
        "gpu_backend_requested": args.gpu_backend,
    }
    return capabilities


def launch_background_profiler(name, cmd, log_path=None, shutdown_grace_s=10, expected_outputs=None):
    log_handle = None
    stdout = subprocess.DEVNULL
    stderr = subprocess.DEVNULL
    if log_path is not None:
        log_handle = open(log_path, "w")
        stdout = log_handle
        stderr = subprocess.STDOUT

    proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr)
    return {
        "name": name,
        "cmd": cmd,
        "proc": proc,
        "log_handle": log_handle,
        "log_path": log_path,
        "shutdown_grace_s": shutdown_grace_s,
        "expected_outputs": expected_outputs or [],
    }


def stop_background_profiler(entry):
    proc = entry["proc"]
    grace = entry.get("shutdown_grace_s", 10)
    name = entry["name"]

    try:
        if proc.poll() is not None:
            print(f"  {name}: already exited")
        elif grace and grace > 0:
            try:
                proc.wait(timeout=grace)
                print(f"  {name}: completed naturally")
            except subprocess.TimeoutExpired:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=grace)
                print(f"  {name}: stopped")
        else:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=grace or 10)
            print(f"  {name}: stopped")
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        print(f"  {name}: killed (timeout)")
    except Exception as exc:
        print(f"  {name}: error stopping: {exc}")
    finally:
        if entry["log_handle"] is not None:
            entry["log_handle"].close()

    return {
        "returncode": proc.returncode,
        "log_path": entry["log_path"],
        "expected_outputs": {
            path: os.path.exists(path) for path in entry.get("expected_outputs", [])
        },
    }


def snapshot_state(script_dir, output_dir, label, capture_cpuidle, capture_msr):
    temp_needed = not capture_cpuidle
    snapshot_path = os.path.join(output_dir, f"cpuidle_{label}.json")
    if temp_needed:
        snapshot_path = os.path.join(output_dir, f".tmp_state_snapshot_{label}.json")
    msr_path = os.path.join(output_dir, "msr_state.json") if capture_msr and label == "before" else None

    cmd = [
        sys.executable,
        os.path.join(script_dir, "state_snapshot.py"),
        "--output",
        snapshot_path,
        "--label",
        label,
    ]
    if msr_path:
        cmd += ["--msr_output", msr_path]

    result = subprocess.run(cmd, capture_output=True, text=True)
    success = result.returncode == 0
    if temp_needed and os.path.exists(snapshot_path):
        os.remove(snapshot_path)
    return {
        "success": success,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
        "snapshot_path": None if temp_needed else snapshot_path,
        "msr_path": msr_path if msr_path and os.path.exists(msr_path) else None,
    }


def collect_system_info():
    return {
        "uname": run_shell_capture("uname -a"),
        "cpu_model": run_shell_capture("lscpu | head -20"),
        "cpu_topology": run_shell_capture("lscpu -e=cpu,node,socket,core,online"),
        "numa_hardware": run_shell_capture("numactl --hardware 2>/dev/null || echo numactl unavailable"),
        "online_cpus": run_shell_capture("cat /sys/devices/system/cpu/online"),
        "isolated_cpus": run_shell_capture("cat /sys/devices/system/cpu/isolated 2>/dev/null || true"),
        "governor": run_shell_capture("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "available_governors": run_shell_capture("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors"),
        "cpuidle_governor": run_shell_capture("cat /sys/devices/system/cpu/cpuidle/current_governor_ro || cat /sys/devices/system/cpu/cpuidle/current_governor"),
        "cpuidle_driver": run_shell_capture("cat /sys/devices/system/cpu/cpuidle/current_driver"),
        "cpuidle_states_cpu0": run_shell_capture(
            "for d in /sys/devices/system/cpu/cpu0/cpuidle/state*; do "
            "echo \"$(basename $d) name=$(cat $d/name 2>/dev/null) "
            "disable=$(cat $d/disable 2>/dev/null) "
            "latency_us=$(cat $d/latency 2>/dev/null) "
            "residency_us=$(cat $d/residency 2>/dev/null)\"; "
            "done"
        ),
        "gpu": run_shell_capture("nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader"),
        "gpu_list": run_shell_capture("nvidia-smi -L 2>/dev/null || true"),
        "gpu_topology": run_shell_capture("nvidia-smi topo -m 2>/dev/null || true"),
        "gpu_clocks": run_shell_capture("nvidia-smi --query-gpu=index,name,clocks.current.graphics,clocks.current.memory --format=csv,noheader 2>/dev/null || true"),
        "irq_snapshot": run_shell_capture("grep -i 'nvidia\\|mlx\\|eth\\|nvme' /proc/interrupts 2>/dev/null | head -120 || true"),
        "irqbalance_status": run_shell_capture("systemctl is-active irqbalance 2>/dev/null || echo unavailable"),
        "kernel_cmdline": run_shell_capture("cat /proc/cmdline"),
    }


def run_profiling(args):
    output_dir = args.output
    ensure_dir(output_dir)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 70)
    print("18-742 ML Training CPU Profiling Orchestrator")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Training command: {args.cmd}")

    capabilities = collect_capabilities(args)
    config = vars(args).copy()
    config["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    config["perf_mode"] = "system-wide"
    config["capabilities"] = capabilities
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print("\n[0/7] Collecting system info...")
    sys_info = collect_system_info()
    with open(os.path.join(output_dir, "system_info.json"), "w") as f:
        json.dump(sys_info, f, indent=2)
    print(f"  Governor: {sys_info.get('governor', 'unknown')}")
    print(f"  cpuidle: {sys_info.get('cpuidle_governor', 'unknown')} / {sys_info.get('cpuidle_driver', 'unknown')}")
    print(f"  GPU: {sys_info.get('gpu', 'unknown')}")

    snapshot_results = {}
    if args.cpuidle_snapshot or args.msr_snapshot:
        print("[1/7] Capturing pre-run state snapshot...")
        snapshot_results["before"] = snapshot_state(
            script_dir,
            output_dir,
            "before",
            capture_cpuidle=args.cpuidle_snapshot,
            capture_msr=args.msr_snapshot,
        )
    else:
        print("[1/7] State snapshots disabled.")

    profiler_procs = []
    collector_status = {}

    print(f"[2/7] Starting core samplers...")
    rapl_output = os.path.join(output_dir, "rapl_trace.csv")
    rapl_cmd = [
        sys.executable,
        os.path.join(script_dir, "rapl_sampler.py"),
        "--interval_ms",
        str(args.rapl_interval_ms),
        "--output",
        rapl_output,
    ]
    profiler_procs.append(
        launch_background_profiler(
            "RAPL",
            rapl_cmd,
            os.path.join(output_dir, "rapl_sampler.log"),
            expected_outputs=[rapl_output],
        )
    )

    gpu_output = os.path.join(output_dir, "gpu_trace.csv")
    gpu_cmd = [
        sys.executable,
        os.path.join(script_dir, "gpu_sampler.py"),
        "--interval_ms",
        str(args.gpu_interval_ms),
        "--output",
        gpu_output,
        "--backend",
        args.gpu_backend,
        "--metadata_output",
        os.path.join(output_dir, "gpu_sampler_metadata.json"),
    ]
    profiler_procs.append(
        launch_background_profiler(
            "GPU",
            gpu_cmd,
            os.path.join(output_dir, "gpu_sampler.log"),
            expected_outputs=[gpu_output, os.path.join(output_dir, "gpu_sampler_metadata.json")],
        )
    )

    cstate_output = os.path.join(output_dir, "cstate_trace.csv")
    cstate_cmd = [
        sys.executable,
        os.path.join(script_dir, "cstate_monitor.py"),
        "--interval_ms",
        str(args.cstate_interval_ms),
        "--output",
        cstate_output,
    ]
    profiler_procs.append(
        launch_background_profiler(
            "C-state",
            cstate_cmd,
            os.path.join(output_dir, "cstate_monitor.log"),
            expected_outputs=[cstate_output],
        )
    )

    print("[3/7] Starting perf TopDown...")
    tma_output = os.path.join(output_dir, "tma_results.json")
    perf_log = os.path.join(output_dir, "perf_topdown.log")
    perf_cmd = [
        sys.executable,
        os.path.join(script_dir, "perf_topdown.py"),
        "--system-wide",
        "--duration",
        str(args.perf_duration),
        "--output",
        tma_output,
    ]
    if args.perf_interval:
        perf_cmd += ["--interval", str(args.perf_interval)]
    if args.perf_cores:
        perf_cmd += ["--cores", args.perf_cores]
    profiler_procs.append(
        launch_background_profiler(
            "perf",
            perf_cmd,
            perf_log,
            shutdown_grace_s=10,
            expected_outputs=[tma_output, os.path.join(output_dir, "tma_results_raw.txt"), perf_log],
        )
    )

    print("[4/7] Starting optional collectors...")
    if args.trace_idle_events or args.trace_sched_migrate or args.trace_gpu_irq or args.trace_cpu_frequency:
        if capabilities["commands"]["trace-cmd"]:
            ftrace_cmd = [
                sys.executable,
                os.path.join(script_dir, "ftrace_sampler.py"),
                "--output_dir",
                output_dir,
            ]
            if args.trace_idle_events:
                ftrace_cmd.append("--trace_idle_events")
            if args.trace_cpu_frequency:
                ftrace_cmd.append("--trace_cpu_frequency")
            if args.trace_sched_migrate:
                ftrace_cmd.append("--trace_sched_migrate")
            if args.trace_gpu_irq:
                ftrace_cmd.append("--trace_gpu_irq")
            if args.gpu_irq_filter:
                ftrace_cmd += ["--gpu_irq_filter", args.gpu_irq_filter]

            profiler_procs.append(
                launch_background_profiler(
                    "ftrace",
                    ftrace_cmd,
                    os.path.join(output_dir, "ftrace_sampler.log"),
                    shutdown_grace_s=600,
                    expected_outputs=[
                        os.path.join(output_dir, "ftrace_trace.dat"),
                        os.path.join(output_dir, "ftrace_report.txt"),
                        os.path.join(output_dir, "idle_events.csv"),
                        os.path.join(output_dir, "cpu_frequency_events.csv"),
                    ],
                )
            )
            collector_status["ftrace"] = "requested"
        else:
            collector_status["ftrace"] = "unsupported: trace-cmd not found"
    else:
        collector_status["ftrace"] = "disabled"

    supported_cache_events = capabilities["cache_events"]["supported"]
    if supported_cache_events:
        cache_output = os.path.join(output_dir, "cache_events.csv")
        cache_cmd = [
            sys.executable,
            os.path.join(script_dir, "perf_event_sampler.py"),
            "--events",
            ",".join(supported_cache_events),
            "--interval_ms",
            str(args.cache_interval_ms),
            "--output",
            cache_output,
            "--metadata_output",
            os.path.join(output_dir, "cache_events_metadata.json"),
        ]
        profiler_procs.append(
            launch_background_profiler(
                "cache-events",
                cache_cmd,
                os.path.join(output_dir, "cache_events.log"),
                shutdown_grace_s=20,
                expected_outputs=[
                    cache_output,
                    os.path.join(output_dir, "cache_events_raw.txt"),
                    os.path.join(output_dir, "cache_events_metadata.json"),
                ],
            )
        )
        collector_status["cache_events"] = "requested"
    else:
        collector_status["cache_events"] = "unsupported or disabled"

    print(f"[5/7] Starting training: {args.cmd}")
    train_start = time.time()
    train_proc = None
    train_log = os.path.join(output_dir, "training_output.log")
    train_duration = 0.0
    train_returncode = -1

    try:
        train_proc = subprocess.Popen(
            args.cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        with open(train_log, "w") as log_f:
            for line in iter(train_proc.stdout.readline, b""):
                decoded = line.decode("utf-8", errors="replace")
                sys.stdout.write(decoded)
                log_f.write(decoded)
            train_proc.wait()

        train_duration = time.time() - train_start
        train_returncode = train_proc.returncode
        print(f"\n  Training finished in {train_duration:.1f}s (exit code: {train_returncode})")
    except KeyboardInterrupt:
        print("\n  Interrupted - stopping training...")
        if train_proc is not None and train_proc.poll() is None:
            train_proc.terminate()
            train_proc.wait()
        train_duration = time.time() - train_start
        train_returncode = -1

    print("[6/7] Stopping profilers...")
    for entry in profiler_procs:
        collector_status[entry["name"]] = stop_background_profiler(entry)

    if args.cpuidle_snapshot or args.msr_snapshot:
        print("[7/7] Capturing post-run state snapshot...")
        snapshot_results["after"] = snapshot_state(
            script_dir,
            output_dir,
            "after",
            capture_cpuidle=args.cpuidle_snapshot,
            capture_msr=False,
        )
    else:
        print("[7/7] Post-run state snapshot skipped.")

    metadata = {
        "train_duration_s": train_duration,
        "train_returncode": train_returncode,
        "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "perf_mode": "system-wide",
        "capabilities": capabilities,
        "collectors": collector_status,
        "snapshots": snapshot_results,
        "output_files": {
            "rapl": rapl_output,
            "gpu": gpu_output,
            "cstate": cstate_output,
            "tma": tma_output,
            "perf_log": perf_log,
            "training_log": train_log,
        },
    }
    with open(os.path.join(output_dir, "run_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 70)
    print("Profiling complete! Output files:")
    for label, path in [
        ("RAPL trace", rapl_output),
        ("GPU trace", gpu_output),
        ("C-state trace", cstate_output),
        ("TMA results", tma_output),
        ("Training log", train_log),
        ("Run metadata", os.path.join(output_dir, "run_metadata.json")),
    ]:
        print(f"  {label:<14} {path}")
    if args.cpuidle_snapshot:
        print(f"  cpuidle before  {os.path.join(output_dir, 'cpuidle_before.json')}")
        print(f"  cpuidle after   {os.path.join(output_dir, 'cpuidle_after.json')}")
    if args.msr_snapshot:
        print(f"  msr state       {os.path.join(output_dir, 'msr_state.json')}")
    if args.trace_idle_events or args.trace_cpu_frequency:
        print(f"  idle events     {os.path.join(output_dir, 'idle_events.csv')}")
    if supported_cache_events:
        print(f"  cache events    {os.path.join(output_dir, 'cache_events.csv')}")
    print(f"\nNext: python3 analyze_results.py --input {output_dir}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="ML Training CPU Profiling Orchestrator")
    parser.add_argument("--cmd", type=str, required=True, help="Training command to profile")
    parser.add_argument("--output", type=str, default="results/run1", help="Output directory for profiling data")
    parser.add_argument("--rapl_interval_ms", type=float, default=1.0, help="RAPL sampling interval in ms")
    parser.add_argument("--gpu_interval_ms", type=float, default=100.0, help="GPU telemetry interval in ms")
    parser.add_argument("--cstate_interval_ms", type=float, default=100.0, help="Coarse C-state interval in ms")
    parser.add_argument("--perf_duration", type=float, default=60.0, help="perf TopDown duration in seconds")
    parser.add_argument("--perf_interval", type=float, default=1.0, help="perf TopDown interval in seconds")
    parser.add_argument("--perf_cores", type=str, default=None, help="Optional CPU core list for perf")
    parser.add_argument("--trace_idle_events", type=parse_bool, nargs="?", const=True, default=True, help="Enable high-resolution power:cpu_idle tracing (default: on)")
    parser.add_argument("--trace_sched_migrate", type=parse_bool, nargs="?", const=True, default=False, help="Enable sched:sched_migrate_task tracing (default: off)")
    parser.add_argument("--trace_gpu_irq", type=parse_bool, nargs="?", const=True, default=False, help="Enable GPU IRQ tracing (default: off)")
    parser.add_argument("--gpu_irq_filter", type=str, default=None, help="Optional IRQ number or name substring for GPU IRQ filtering")
    parser.add_argument("--trace_cpu_frequency", type=parse_bool, nargs="?", const=True, default=True, help="Enable power:cpu_frequency tracing (default: on)")
    parser.add_argument("--cache_events", type=str, default=DEFAULT_CACHE_EVENTS, help="Comma-separated perf event list for cache characterization")
    parser.add_argument("--cache_interval_ms", type=float, default=100.0, help="Sampling interval for cache event sampler in ms")
    parser.add_argument("--msr_snapshot", type=parse_bool, nargs="?", const=True, default=True, help="Capture MSR/governor snapshot before the run")
    parser.add_argument("--cpuidle_snapshot", type=parse_bool, nargs="?", const=True, default=True, help="Capture cpuidle snapshots before and after the run")
    parser.add_argument(
        "--gpu_backend",
        type=str,
        default="auto",
        choices=["auto", "nvml", "nvidia-smi"],
        help="Preferred GPU telemetry backend",
    )
    args = parser.parse_args()

    run_profiling(args)


if __name__ == "__main__":
    main()
