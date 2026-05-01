#!/usr/bin/env python3
"""
run_cstate_sweep.py - Sweep cpuidle state configurations for one workload.

This script is meant to be run on the target Linux machine with root
privileges. It wraps profile_orchestrator.py so the only required input is the
workload command string. By default it performs a cumulative sweep over the
available cpuidle states:

    POLL only
    POLL + C1
    POLL + C1 + C1E
    ...
    POLL + ... + deepest available state

It restores the original cpuidle disable mask even if the sweep is
interrupted, and writes a sweep manifest summarizing what ran.
"""

import argparse
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time


CPU_SYSFS_ROOT = "/sys/devices/system/cpu"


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


def sanitize_name(name):
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def parse_int_list(value):
    result = []
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise argparse.ArgumentTypeError(f"Invalid range: {chunk}")
            result.extend(range(start, end + 1))
        else:
            result.append(int(chunk))
    return sorted(set(result))


def cpu_dirs():
    base = pathlib.Path(CPU_SYSFS_ROOT)
    return sorted(
        path for path in base.glob("cpu[0-9]*") if path.is_dir() and path.name[3:].isdigit()
    )


def read_text(path):
    try:
        return pathlib.Path(path).read_text().strip()
    except Exception:
        return None


def write_text(path, value):
    pathlib.Path(path).write_text(str(value))


def read_int(path):
    text = read_text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def discover_cpu_topology():
    topology = []
    for cpu_dir in cpu_dirs():
        cpu_id = int(cpu_dir.name[3:])
        topo_dir = cpu_dir / "topology"
        if not topo_dir.is_dir():
            continue
        socket = read_int(topo_dir / "physical_package_id")
        core_id = read_int(topo_dir / "core_id")
        if socket is None or core_id is None:
            continue
        topology.append(
            {
                "cpu": cpu_id,
                "socket": socket,
                "core_id": core_id,
            }
        )
    return sorted(topology, key=lambda entry: (entry["socket"], entry["core_id"], entry["cpu"]))


def group_topology_by_socket_and_core(topology):
    grouped = {}
    for entry in topology:
        grouped.setdefault(entry["socket"], {})
        grouped[entry["socket"]].setdefault(entry["core_id"], [])
        grouped[entry["socket"]][entry["core_id"]].append(entry["cpu"])
    for socket in grouped.values():
        for siblings in socket.values():
            siblings.sort()
    return grouped


def max_threads_per_core(grouped):
    max_threads = 1
    for socket_map in grouped.values():
        for siblings in socket_map.values():
            max_threads = max(max_threads, len(siblings))
    return max_threads


def build_cpu_selection(topology, sockets=None, num_cores=None, threads_per_core=1, distribution="pack"):
    grouped = group_topology_by_socket_and_core(topology)
    available_sockets = sorted(grouped)
    selected_sockets = available_sockets if sockets is None else [sock for sock in sockets if sock in grouped]
    if not selected_sockets:
        raise SystemExit("No valid sockets selected for CPU placement.")

    ordered_cores = []
    if distribution == "pack":
        for socket in selected_sockets:
            for core_id in sorted(grouped[socket]):
                ordered_cores.append((socket, core_id, grouped[socket][core_id]))
    else:
        per_socket = {socket: sorted(grouped[socket]) for socket in selected_sockets}
        while any(per_socket.values()):
            for socket in selected_sockets:
                if per_socket[socket]:
                    core_id = per_socket[socket].pop(0)
                    ordered_cores.append((socket, core_id, grouped[socket][core_id]))

    if num_cores is not None:
        ordered_cores = ordered_cores[:num_cores]

    selected_cpus = []
    core_records = []
    for socket, core_id, siblings in ordered_cores:
        chosen_siblings = siblings[:threads_per_core]
        selected_cpus.extend(chosen_siblings)
        core_records.append(
            {
                "socket": socket,
                "core_id": core_id,
                "cpus": chosen_siblings,
            }
        )

    return sorted(selected_cpus), core_records


def generate_recommended_variants(topology):
    grouped = group_topology_by_socket_and_core(topology)
    socket_ids = sorted(grouped)
    if not socket_ids:
        return []

    threads_max = max_threads_per_core(grouped)
    cores_per_socket = min(len(grouped[socket]) for socket in socket_ids)
    total_physical_cores = sum(len(grouped[socket]) for socket in socket_ids)
    variants = [
        {
            "name": "default_scheduler",
            "description": "No taskset binding; let the OS scheduler place the workload.",
            "cpu_selection_mode": "default_scheduler",
            "cpu_list": None,
        }
    ]

    candidate_core_counts = []
    for count in [4, 8, 10, 12, 16, 20]:
        if count <= total_physical_cores:
            candidate_core_counts.append(count)

    for socket in socket_ids:
        for count in candidate_core_counts:
            if count > len(grouped[socket]):
                continue
            for threads in [1, threads_max]:
                if threads > threads_max:
                    continue
                cpu_list, core_records = build_cpu_selection(
                    topology,
                    sockets=[socket],
                    num_cores=count,
                    threads_per_core=threads,
                    distribution="pack",
                )
                variants.append(
                    {
                        "name": f"socket{socket}_{count}c_{threads}t_pack",
                        "description": f"Pack onto socket {socket}, {count} physical cores, {threads} thread(s) per core.",
                        "cpu_selection_mode": "auto_socket_selection",
                        "sockets": [socket],
                        "num_cores": count,
                        "threads_per_core": threads,
                        "distribution": "pack",
                        "cpu_list": cpu_list,
                        "core_records": core_records,
                    }
                )

    if len(socket_ids) > 1:
        for count in candidate_core_counts:
            for threads in [1, threads_max]:
                if threads > threads_max:
                    continue
                for distribution in ["spread", "pack"]:
                    cpu_list, core_records = build_cpu_selection(
                        topology,
                        sockets=socket_ids,
                        num_cores=count,
                        threads_per_core=threads,
                        distribution=distribution,
                    )
                    variants.append(
                        {
                            "name": f"dualsocket_{count}c_{threads}t_{distribution}",
                            "description": f"Use both sockets with {count} physical cores total, {threads} thread(s) per core, {distribution} placement.",
                            "cpu_selection_mode": "auto_socket_selection",
                            "sockets": socket_ids,
                            "num_cores": count,
                            "threads_per_core": threads,
                            "distribution": distribution,
                            "cpu_list": cpu_list,
                            "core_records": core_records,
                        }
                    )

    return variants


def format_cpu_list(cpu_list):
    return ",".join(str(cpu) for cpu in cpu_list)


def wrap_workload_with_taskset(workload, cpu_list):
    cpu_text = format_cpu_list(cpu_list)
    return f"taskset -c {cpu_text} bash -lc {shlex.quote(workload)}"


def discover_states(cpu_dir):
    states = []
    cpuidle_dir = cpu_dir / "cpuidle"
    if not cpuidle_dir.is_dir():
        raise RuntimeError(f"cpuidle not available under {cpuidle_dir}")

    for state_dir in sorted(cpuidle_dir.glob("state*"), key=lambda p: int(p.name[5:])):
        name = read_text(state_dir / "name")
        if not name:
            continue
        states.append(
            {
                "dirname": state_dir.name,
                "index": int(state_dir.name[5:]),
                "name": name,
                "name_key": sanitize_name(name),
                "disable": int(read_text(state_dir / "disable") or 0),
                "latency_us": read_text(state_dir / "latency"),
                "target_residency_us": read_text(state_dir / "residency"),
            }
        )
    if not states:
        raise RuntimeError(f"No cpuidle states found under {cpuidle_dir}")
    return states


def capture_disable_snapshot():
    snapshot = {"cpus": {}, "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for cpu_dir in cpu_dirs():
        cpu_state = {}
        cpuidle_dir = cpu_dir / "cpuidle"
        if not cpuidle_dir.is_dir():
            continue
        for state_dir in sorted(cpuidle_dir.glob("state*"), key=lambda p: int(p.name[5:])):
            disable_text = read_text(state_dir / "disable")
            if disable_text is None:
                continue
            cpu_state[state_dir.name] = int(disable_text)
        snapshot["cpus"][cpu_dir.name] = cpu_state
    return snapshot


def restore_disable_snapshot(snapshot):
    for cpu_name, state_map in snapshot.get("cpus", {}).items():
        for state_dirname, disable_value in state_map.items():
            state_name = read_text(
                pathlib.Path(CPU_SYSFS_ROOT) / cpu_name / "cpuidle" / state_dirname / "name"
            )
            if state_name and state_name.upper() == "POLL":
                continue
            disable_path = pathlib.Path(CPU_SYSFS_ROOT) / cpu_name / "cpuidle" / state_dirname / "disable"
            if disable_path.exists():
                write_text(disable_path, disable_value)


def build_cumulative_configs(states):
    configs = []
    enabled_so_far = set()
    for state in states:
        enabled_so_far.add(state["dirname"])
        label = "poll_only" if state["name"].upper() == "POLL" else f"up_to_{state['name_key']}"
        configs.append(
            {
                "name": label,
                "enabled_state_dirnames": sorted(enabled_so_far, key=lambda s: int(s[5:])),
                "deepest_state": state["name"],
                "state_count": len(enabled_so_far),
            }
        )
    return configs


def build_onehot_configs(states):
    poll_dirnames = {state["dirname"] for state in states if state["name"].upper() == "POLL"}
    configs = [
        {
            "name": "poll_only",
            "enabled_state_dirnames": sorted(poll_dirnames, key=lambda s: int(s[5:])),
            "deepest_state": "POLL",
            "state_count": len(poll_dirnames),
        }
    ]
    for state in states:
        if state["name"].upper() == "POLL":
            continue
        enabled = set(poll_dirnames)
        enabled.add(state["dirname"])
        configs.append(
            {
                "name": f"only_{state['name_key']}",
                "enabled_state_dirnames": sorted(enabled, key=lambda s: int(s[5:])),
                "deepest_state": state["name"],
                "state_count": len(enabled),
            }
        )
    return configs


def apply_config(config, states):
    enabled = set(config["enabled_state_dirnames"])
    for cpu_dir in cpu_dirs():
        cpuidle_dir = cpu_dir / "cpuidle"
        if not cpuidle_dir.is_dir():
            continue
        for state in states:
            if state["name"].upper() == "POLL":
                continue
            disable_value = 0 if state["dirname"] in enabled else 1
            disable_path = cpuidle_dir / state["dirname"] / "disable"
            if disable_path.exists():
                write_text(disable_path, disable_value)


def verify_current_config(states):
    cpu0_dir = pathlib.Path(CPU_SYSFS_ROOT) / "cpu0"
    observed = {}
    for state in states:
        disable_text = read_text(cpu0_dir / "cpuidle" / state["dirname"] / "disable")
        if disable_text is not None:
            observed[state["dirname"]] = int(disable_text)
    return observed


def validate_passthrough(args):
    blocked = {"--cmd", "--output"}
    collisions = [arg for arg in args if arg in blocked]
    if collisions:
        raise SystemExit(
            "Do not pass orchestrator --cmd or --output through this sweep wrapper; "
            f"they are managed here. Offending args: {', '.join(collisions)}"
        )


def run_command(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def build_run_id(index, config_name):
    return f"{index:02d}_{config_name}"


def install_signal_handlers(cleanup):
    def handler(signum, frame):
        cleanup()
        raise SystemExit(f"Interrupted by signal {signum}")

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def main():
    parser = argparse.ArgumentParser(
        description="Sweep cpuidle state configurations for one workload"
    )
    parser.add_argument("workload", help="Workload command string to profile")
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root output directory for the full sweep (default: results/cstate_sweep_<timestamp>)",
    )
    parser.add_argument(
        "--strategy",
        choices=["cumulative", "onehot"],
        default="cumulative",
        help="How to sweep the available states (default: cumulative)",
    )
    parser.add_argument(
        "--analyze",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Run analyze_results.py after each completed run (default: on)",
    )
    parser.add_argument(
        "--stop_on_failure",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="Stop the sweep if one configuration fails (default: off)",
    )
    parser.add_argument(
        "--settle_s",
        type=float,
        default=1.0,
        help="Sleep after each state reconfiguration before launching the workload",
    )
    parser.add_argument(
        "--orchestrator",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "profile_orchestrator.py"),
        help="Path to profile_orchestrator.py",
    )
    parser.add_argument(
        "--analyzer",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "analyze_results.py"),
        help="Path to analyze_results.py",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the planned sweep and exit without changing cpuidle state",
    )
    parser.add_argument(
        "--cpu_list",
        type=str,
        default=None,
        help="Explicit CPU list/range to bind the workload to, for example 0-7,20-27",
    )
    parser.add_argument(
        "--sockets",
        type=str,
        default=None,
        help="Optional socket list to select CPUs from, for example 0 or 0,1",
    )
    parser.add_argument(
        "--num_cores",
        type=int,
        default=None,
        help="Number of physical cores to use across the selected socket set",
    )
    parser.add_argument(
        "--threads_per_core",
        type=int,
        choices=[1, 2],
        default=1,
        help="How many SMT siblings to use per selected core when auto-building a CPU set",
    )
    parser.add_argument(
        "--distribution",
        choices=["pack", "spread"],
        default="pack",
        help="How to distribute selected cores across sockets when auto-building a CPU set",
    )
    parser.add_argument(
        "--list_variants",
        action="store_true",
        help="Print topology-aware recommended CPU placement variants and exit",
    )
    args, passthrough = parser.parse_known_args()
    validate_passthrough(passthrough)

    if os.name != "posix":
        raise SystemExit("This script must run on the target Linux machine, not on Windows.")
    if os.geteuid() != 0:
        raise SystemExit("This script must be run as root so it can modify cpuidle state.")

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_root = args.output_root or os.path.join("results", f"cstate_sweep_{timestamp}")
    output_root = os.path.abspath(output_root)
    ensure_dir(output_root)

    topology = discover_cpu_topology()
    recommended_variants = generate_recommended_variants(topology)

    if args.list_variants:
        print("=" * 72)
        print("Recommended CPU placement variants")
        print("=" * 72)
        for variant in recommended_variants:
            print(f"- {variant['name']}")
            print(f"  {variant['description']}")
            if variant.get("cpu_list"):
                print(f"  CPUs: {format_cpu_list(variant['cpu_list'])}")
        return

    selected_cpus = None
    selected_core_records = None
    workload_cmd = args.workload
    if args.cpu_list:
        selected_cpus = parse_int_list(args.cpu_list)
        selected_core_records = None
        workload_cmd = wrap_workload_with_taskset(args.workload, selected_cpus)
    elif args.sockets is not None or args.num_cores is not None:
        selected_sockets = None if args.sockets is None else parse_int_list(args.sockets)
        selected_cpus, selected_core_records = build_cpu_selection(
            topology,
            sockets=selected_sockets,
            num_cores=args.num_cores,
            threads_per_core=args.threads_per_core,
            distribution=args.distribution,
        )
        workload_cmd = wrap_workload_with_taskset(args.workload, selected_cpus)

    states = discover_states(pathlib.Path(CPU_SYSFS_ROOT) / "cpu0")
    configs = (
        build_cumulative_configs(states)
        if args.strategy == "cumulative"
        else build_onehot_configs(states)
    )

    original_snapshot = capture_disable_snapshot()
    cleanup_ran = False

    def cleanup():
        nonlocal cleanup_ran
        if cleanup_ran:
            return
        restore_disable_snapshot(original_snapshot)
        cleanup_ran = True

    install_signal_handlers(cleanup)

    manifest = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workload": args.workload,
        "effective_workload": workload_cmd,
        "strategy": args.strategy,
        "output_root": output_root,
        "states": states,
        "cpu_topology": topology,
        "recommended_variants": recommended_variants,
        "selected_cpus": selected_cpus,
        "selected_core_records": selected_core_records,
        "cpu_selection_mode": (
            "explicit_cpu_list"
            if args.cpu_list
            else "auto_socket_selection"
            if (args.sockets is not None or args.num_cores is not None)
            else "default_scheduler"
        ),
        "passthrough_orchestrator_args": passthrough,
        "runs": [],
        "original_disable_snapshot": os.path.join(output_root, "original_cpuidle_disable_snapshot.json"),
    }
    pathlib.Path(manifest["original_disable_snapshot"]).write_text(json.dumps(original_snapshot, indent=2))

    sweep_plan_path = os.path.join(output_root, "sweep_plan.json")
    pathlib.Path(sweep_plan_path).write_text(json.dumps({"configs": configs}, indent=2))

    print("=" * 72)
    print("C-state sweep wrapper")
    print("=" * 72)
    print(f"Output root : {output_root}")
    print(f"Workload    : {args.workload}")
    if workload_cmd != args.workload:
        print(f"CPU binding : {format_cpu_list(selected_cpus)}")
        print(f"Wrapped cmd : {workload_cmd}")
    else:
        print("CPU binding : default scheduler placement")
    print(f"Strategy    : {args.strategy}")
    print("States      : " + ", ".join(state["name"] for state in states))
    print("Configs     : " + ", ".join(config["name"] for config in configs))
    print("=" * 72)

    if args.dry_run:
        cleanup()
        return

    try:
        for index, config in enumerate(configs):
            run_id = build_run_id(index, config["name"])
            run_dir = os.path.join(output_root, run_id)
            ensure_dir(run_dir)

            print(f"\n[{index + 1}/{len(configs)}] Applying config: {config['name']}")
            print("  Enabled states: " + ", ".join(config["enabled_state_dirnames"]))
            apply_config(config, states)
            time.sleep(max(args.settle_s, 0.0))

            observed = verify_current_config(states)
            config_result = {
                "run_id": run_id,
                "config": config,
                "output_dir": run_dir,
                "observed_cpu0_disable": observed,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            orchestrator_cmd = [
                sys.executable,
                os.path.abspath(args.orchestrator),
                "--cmd",
                workload_cmd,
                "--output",
                run_dir,
                *passthrough,
            ]
            print("  Launching orchestrator...")
            orchestrator_result = run_command(orchestrator_cmd, cwd=os.path.dirname(os.path.abspath(args.orchestrator)))
            config_result["orchestrator"] = {
                "returncode": orchestrator_result.returncode,
                "stdout_tail": "\n".join(orchestrator_result.stdout.splitlines()[-20:]),
                "stderr_tail": "\n".join(orchestrator_result.stderr.splitlines()[-20:]),
            }

            if args.analyze and orchestrator_result.returncode == 0:
                print("  Running analyzer...")
                analyzer_cmd = [
                    sys.executable,
                    os.path.abspath(args.analyzer),
                    "--input",
                    run_dir,
                ]
                analyzer_result = run_command(analyzer_cmd, cwd=os.path.dirname(os.path.abspath(args.analyzer)))
                config_result["analyzer"] = {
                    "returncode": analyzer_result.returncode,
                    "stdout_tail": "\n".join(analyzer_result.stdout.splitlines()[-20:]),
                    "stderr_tail": "\n".join(analyzer_result.stderr.splitlines()[-20:]),
                }
            else:
                config_result["analyzer"] = {"skipped": True}

            config_result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            manifest["runs"].append(config_result)
            pathlib.Path(os.path.join(output_root, "sweep_manifest.json")).write_text(
                json.dumps(manifest, indent=2)
            )

            if orchestrator_result.returncode != 0 and args.stop_on_failure:
                raise SystemExit(f"Stopping after failed configuration: {config['name']}")
    finally:
        cleanup()
        manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifest["restored_original_cpuidle_state"] = True
        pathlib.Path(os.path.join(output_root, "sweep_manifest.json")).write_text(
            json.dumps(manifest, indent=2)
        )

    print("\nSweep complete.")
    print(f"Manifest: {os.path.join(output_root, 'sweep_manifest.json')}")


if __name__ == "__main__":
    main()
