#!/usr/bin/env python3
"""
run_experiment_matrix.py - High-level experiment automation presets.

This script builds on top of the existing profiling toolkit to automate the
most common experiment matrices:

  - TA-facing 2x2: default/pinned x deep-state off/on
  - core-count sweeps
  - placement/topology sweeps

It restores the original cpuidle configuration even if interrupted.
"""

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

from run_cstate_sweep import (
    apply_config,
    build_cpu_selection,
    capture_disable_snapshot,
    discover_cpu_topology,
    discover_states,
    format_cpu_list,
    generate_recommended_variants,
    parse_bool,
    parse_int_list,
    restore_disable_snapshot,
    verify_current_config,
    wrap_workload_with_taskset,
)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def run_command(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def validate_passthrough(args):
    blocked = {"--cmd", "--output"}
    collisions = [arg for arg in args if arg in blocked]
    if collisions:
        raise SystemExit(
            "Do not pass orchestrator --cmd or --output through this wrapper; "
            f"they are managed here. Offending args: {', '.join(collisions)}"
        )


def parse_name_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_deep_modes(value):
    modes = parse_name_list(value)
    invalid = [mode for mode in modes if mode not in {"off", "on"}]
    if invalid:
        raise SystemExit(
            "Invalid deep-state mode(s): "
            + ", ".join(invalid)
            + ". Use a comma-separated subset of: off,on"
        )
    if not modes:
        raise SystemExit("No deep-state modes provided. Use off,on or a subset.")
    return modes


def install_signal_handlers(cleanup):
    def handler(signum, frame):
        cleanup()
        raise SystemExit(f"Interrupted by signal {signum}")

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def find_deep_state(states, deep_state_name):
    lowered = deep_state_name.lower()
    matches = [state for state in states if lowered in state["name"].lower()]
    if matches:
        return sorted(matches, key=lambda state: state["index"])[0]
    non_poll = [state for state in states if state["name"].upper() != "POLL"]
    if non_poll:
        return sorted(non_poll, key=lambda state: state["index"])[-1]
    return None


def build_deep_state_configs(states, deep_state_name):
    target = find_deep_state(states, deep_state_name)
    if target is None:
        enabled_all = [state["dirname"] for state in states]
        return {
            "available": False,
            "target": None,
            "off": {
                "name": f"{deep_state_name.lower()}_off_unavailable",
                "enabled_state_dirnames": enabled_all,
                "description": f"{deep_state_name} not found; leaving all states enabled.",
            },
            "on": {
                "name": f"{deep_state_name.lower()}_on_unavailable",
                "enabled_state_dirnames": enabled_all,
                "description": f"{deep_state_name} not found; leaving all states enabled.",
            },
        }

    enabled_all = [state["dirname"] for state in states]
    enabled_off = [
        state["dirname"]
        for state in states
        if state["index"] < target["index"] or state["name"].upper() == "POLL"
    ]
    return {
        "available": True,
        "target": target,
        "off": {
            "name": f"{target['name_key']}_off",
            "enabled_state_dirnames": enabled_off,
            "description": f"Disable {target['name']} and deeper states.",
        },
        "on": {
            "name": f"{target['name_key']}_on",
            "enabled_state_dirnames": enabled_all,
            "description": f"Enable all discovered states including {target['name']}.",
        },
    }


def build_pinned_selection(args, topology):
    if args.pinned_cpu_list:
        cpu_list = parse_int_list(args.pinned_cpu_list)
        return {
            "mode": "explicit_cpu_list",
            "cpu_list": cpu_list,
            "description": "Pinned placement using explicit CPU list.",
        }

    sockets = [0]
    if args.pinned_sockets:
        sockets = parse_int_list(args.pinned_sockets)

    topology_by_socket = {}
    for entry in topology:
        topology_by_socket.setdefault(entry["socket"], set()).add(entry["core_id"])

    selected_socket = sockets[0] if sockets else sorted(topology_by_socket)[0]
    default_cores = min(8, len(topology_by_socket.get(selected_socket, [])) or 8)
    num_cores = args.pinned_num_cores or default_cores
    threads_per_core = args.pinned_threads_per_core
    distribution = args.pinned_distribution

    cpu_list, core_records = build_cpu_selection(
        topology,
        sockets=sockets,
        num_cores=num_cores,
        threads_per_core=threads_per_core,
        distribution=distribution,
    )
    return {
        "mode": "auto_socket_selection",
        "sockets": sockets,
        "num_cores": num_cores,
        "threads_per_core": threads_per_core,
        "distribution": distribution,
        "cpu_list": cpu_list,
        "core_records": core_records,
        "description": (
            f"Pinned placement using sockets={sockets}, num_cores={num_cores}, "
            f"threads_per_core={threads_per_core}, distribution={distribution}."
        ),
    }


def resolve_placement_variants(topology, requested_names=None):
    recommended = generate_recommended_variants(topology)
    if not requested_names:
        defaults = ["default_scheduler"]
        for name in [
            "socket0_8c_1t_pack",
            "socket1_8c_1t_pack",
            "dualsocket_8c_1t_spread",
            "dualsocket_20c_1t_pack",
        ]:
            if any(variant["name"] == name for variant in recommended):
                defaults.append(name)
        requested_names = defaults

    by_name = {variant["name"]: variant for variant in recommended}
    resolved = []
    for name in requested_names:
        if name not in by_name:
            raise SystemExit(
                f"Unknown placement variant: {name}. "
                "Use --list_variants to see available names."
            )
        resolved.append(by_name[name])
    return recommended, resolved


def build_run_specs(args, topology, states):
    deep_state = build_deep_state_configs(states, args.deep_state_name)
    deep_modes = normalize_deep_modes(args.deep_state_modes)
    if args.matrix == "2x2":
        pinned = build_pinned_selection(args, topology)
        return deep_state, [
            {
                "name": "r00_default_deep_off",
                "placement": {"mode": "default_scheduler", "description": "Default scheduler placement."},
                "cstate": deep_state["off"],
            },
            {
                "name": "r01_default_deep_on",
                "placement": {"mode": "default_scheduler", "description": "Default scheduler placement."},
                "cstate": deep_state["on"],
            },
            {
                "name": "r10_pinned_deep_off",
                "placement": pinned,
                "cstate": deep_state["off"],
            },
            {
                "name": "r11_pinned_deep_on",
                "placement": pinned,
                "cstate": deep_state["on"],
            },
        ]

    if args.matrix == "core-count":
        sockets = None if args.count_sockets is None else parse_int_list(args.count_sockets)
        counts = parse_int_list(args.core_counts)
        specs = []
        for mode in deep_modes:
            cstate = deep_state["on"] if mode == "on" else deep_state["off"]
            for count in counts:
                cpu_list, core_records = build_cpu_selection(
                    topology,
                    sockets=sockets,
                    num_cores=count,
                    threads_per_core=args.count_threads_per_core,
                    distribution=args.count_distribution,
                )
                specs.append(
                    {
                        "name": f"cores_{count}c_{args.count_threads_per_core}t_{args.count_distribution}_{mode}",
                        "placement": {
                            "mode": "auto_socket_selection",
                            "sockets": sockets,
                            "num_cores": count,
                            "threads_per_core": args.count_threads_per_core,
                            "distribution": args.count_distribution,
                            "cpu_list": cpu_list,
                            "core_records": core_records,
                            "description": (
                                f"Core-count sweep using {count} physical cores, "
                                f"{args.count_threads_per_core} thread(s) per core, "
                                f"{args.count_distribution} placement."
                            ),
                        },
                        "cstate": cstate,
                    }
                )
        return deep_state, specs

    if args.matrix == "placement":
        requested_names = None
        if args.placement_variants:
            requested_names = parse_name_list(args.placement_variants)
        recommended, resolved = resolve_placement_variants(topology, requested_names)
        specs = []
        for mode in deep_modes:
            cstate = deep_state["on"] if mode == "on" else deep_state["off"]
            for variant in resolved:
                specs.append(
                    {
                        "name": f"{variant['name']}_{mode}",
                        "placement": variant,
                        "cstate": cstate,
                    }
                )
        return deep_state, specs

    raise SystemExit(f"Unsupported matrix type: {args.matrix}")


def build_effective_workload(base_workload, placement):
    cpu_list = placement.get("cpu_list")
    if cpu_list:
        return wrap_workload_with_taskset(base_workload, cpu_list)
    return base_workload


def main():
    parser = argparse.ArgumentParser(description="Run common profiling experiment matrices")
    parser.add_argument("workload", help="Workload command string to profile")
    parser.add_argument(
        "--matrix",
        choices=["2x2", "core-count", "placement"],
        default="2x2",
        help="Which automation preset to run (default: 2x2)",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=None,
        help="Root output directory for the matrix (default: results/<matrix>_<timestamp>)",
    )
    parser.add_argument(
        "--deep_state_name",
        type=str,
        default="C6",
        help="State name fragment to treat as the deep state of interest (default: C6)",
    )
    parser.add_argument(
        "--deep_state_modes",
        type=str,
        default="off,on",
        help="Comma-separated deep-state modes for non-2x2 matrices: off,on (default: off,on)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many times to repeat each matrix cell (default: 1)",
    )
    parser.add_argument(
        "--analyze",
        type=parse_bool,
        nargs="?",
        const=True,
        default=True,
        help="Run analyze_results.py after each successful run (default: on)",
    )
    parser.add_argument(
        "--stop_on_failure",
        type=parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="Stop after the first failed run (default: off)",
    )
    parser.add_argument(
        "--settle_s",
        type=float,
        default=1.0,
        help="Seconds to wait after cpuidle reconfiguration before launch",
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
        help="Print the planned matrix and exit without running anything",
    )
    parser.add_argument(
        "--list_variants",
        action="store_true",
        help="List available placement variants and exit",
    )
    parser.add_argument(
        "--pinned_cpu_list",
        type=str,
        default=None,
        help="Explicit CPU list for the pinned half of the 2x2 matrix",
    )
    parser.add_argument(
        "--pinned_sockets",
        type=str,
        default=None,
        help="Socket list for pinned 2x2 runs, for example 0 or 0,1",
    )
    parser.add_argument(
        "--pinned_num_cores",
        type=int,
        default=None,
        help="Physical core count for pinned 2x2 runs (default: 8 on the first socket)",
    )
    parser.add_argument(
        "--pinned_threads_per_core",
        type=int,
        choices=[1, 2],
        default=1,
        help="Threads per core for pinned 2x2 runs (default: 1)",
    )
    parser.add_argument(
        "--pinned_distribution",
        choices=["pack", "spread"],
        default="pack",
        help="Distribution for pinned 2x2 runs (default: pack)",
    )
    parser.add_argument(
        "--count_sockets",
        type=str,
        default="0",
        help="Socket list for core-count sweeps (default: 0)",
    )
    parser.add_argument(
        "--core_counts",
        type=str,
        default="4,8,10,16,20",
        help="Physical core counts for core-count sweeps (default: 4,8,10,16,20)",
    )
    parser.add_argument(
        "--count_threads_per_core",
        type=int,
        choices=[1, 2],
        default=1,
        help="Threads per core for core-count sweeps (default: 1)",
    )
    parser.add_argument(
        "--count_distribution",
        choices=["pack", "spread"],
        default="pack",
        help="Distribution for core-count sweeps (default: pack)",
    )
    parser.add_argument(
        "--placement_variants",
        type=str,
        default=None,
        help="Comma-separated placement variant names for placement sweeps",
    )
    args, passthrough = parser.parse_known_args()
    validate_passthrough(passthrough)

    if os.name != "posix":
        raise SystemExit("This script must run on the target Linux machine, not on Windows.")
    if os.geteuid() != 0:
        raise SystemExit("This script must be run as root so it can modify cpuidle state.")

    topology = discover_cpu_topology()
    recommended_variants = generate_recommended_variants(topology)
    if args.list_variants:
        print("=" * 72)
        print("Available placement variants")
        print("=" * 72)
        for variant in recommended_variants:
            print(f"- {variant['name']}")
            print(f"  {variant['description']}")
            if variant.get("cpu_list"):
                print(f"  CPUs: {format_cpu_list(variant['cpu_list'])}")
        return

    states = discover_states(pathlib.Path("/sys/devices/system/cpu/cpu0"))
    deep_state, run_specs = build_run_specs(args, topology, states)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_root = args.output_root or os.path.join("results", f"{args.matrix}_{timestamp}")
    output_root = os.path.abspath(output_root)
    ensure_dir(output_root)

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
        "matrix": args.matrix,
        "workload": args.workload,
        "output_root": output_root,
        "repeats": args.repeats,
        "states": states,
        "deep_state": deep_state,
        "cpu_topology": topology,
        "recommended_variants": recommended_variants,
        "passthrough_orchestrator_args": passthrough,
        "runs": [],
        "original_disable_snapshot": os.path.join(output_root, "original_cpuidle_disable_snapshot.json"),
    }
    pathlib.Path(manifest["original_disable_snapshot"]).write_text(json.dumps(original_snapshot, indent=2))

    plan_payload = {"matrix": args.matrix, "run_specs": run_specs}
    pathlib.Path(os.path.join(output_root, "matrix_plan.json")).write_text(json.dumps(plan_payload, indent=2))

    print("=" * 76)
    print("Experiment matrix runner")
    print("=" * 76)
    print(f"Matrix      : {args.matrix}")
    print(f"Output root : {output_root}")
    print(f"Workload    : {args.workload}")
    print(f"Repeats     : {args.repeats}")
    print(f"Deep state  : {deep_state['target']['name'] if deep_state['target'] else args.deep_state_name}")
    print("Run cells   : " + ", ".join(spec["name"] for spec in run_specs))
    print("=" * 76)

    if args.dry_run:
        cleanup()
        return

    try:
        for repeat_index in range(args.repeats):
            for spec_index, spec in enumerate(run_specs):
                run_name = spec["name"]
                if args.repeats > 1:
                    run_name = f"{run_name}_rep{repeat_index:02d}"
                run_dir = os.path.join(output_root, run_name)
                ensure_dir(run_dir)

                print(f"\n[{spec_index + 1}/{len(run_specs)} rep {repeat_index + 1}/{args.repeats}] {run_name}")
                print(f"  Placement: {spec['placement'].get('description', spec['placement']['mode'])}")
                print(f"  C-state  : {spec['cstate']['description']}")

                apply_config(spec["cstate"], states)
                time.sleep(max(args.settle_s, 0.0))
                observed = verify_current_config(states)
                effective_workload = build_effective_workload(args.workload, spec["placement"])

                orchestrator_cmd = [
                    sys.executable,
                    os.path.abspath(args.orchestrator),
                    "--cmd",
                    effective_workload,
                    "--output",
                    run_dir,
                    *passthrough,
                ]
                orchestrator_result = run_command(
                    orchestrator_cmd,
                    cwd=os.path.dirname(os.path.abspath(args.orchestrator)),
                )

                run_record = {
                    "run_name": run_name,
                    "spec": spec,
                    "repeat_index": repeat_index,
                    "effective_workload": effective_workload,
                    "observed_cpu0_disable": observed,
                    "orchestrator": {
                        "returncode": orchestrator_result.returncode,
                        "stdout_tail": "\n".join(orchestrator_result.stdout.splitlines()[-20:]),
                        "stderr_tail": "\n".join(orchestrator_result.stderr.splitlines()[-20:]),
                    },
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }

                if args.analyze and orchestrator_result.returncode == 0:
                    analyzer_cmd = [
                        sys.executable,
                        os.path.abspath(args.analyzer),
                        "--input",
                        run_dir,
                    ]
                    analyzer_result = run_command(
                        analyzer_cmd,
                        cwd=os.path.dirname(os.path.abspath(args.analyzer)),
                    )
                    run_record["analyzer"] = {
                        "returncode": analyzer_result.returncode,
                        "stdout_tail": "\n".join(analyzer_result.stdout.splitlines()[-20:]),
                        "stderr_tail": "\n".join(analyzer_result.stderr.splitlines()[-20:]),
                    }
                else:
                    run_record["analyzer"] = {"skipped": True}

                run_record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                manifest["runs"].append(run_record)
                pathlib.Path(os.path.join(output_root, "matrix_manifest.json")).write_text(
                    json.dumps(manifest, indent=2)
                )

                if orchestrator_result.returncode != 0 and args.stop_on_failure:
                    raise SystemExit(f"Stopping after failed run: {run_name}")
    finally:
        cleanup()
        manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        manifest["restored_original_cpuidle_state"] = True
        pathlib.Path(os.path.join(output_root, "matrix_manifest.json")).write_text(
            json.dumps(manifest, indent=2)
        )

    print("\nMatrix complete.")
    print(f"Manifest: {os.path.join(output_root, 'matrix_manifest.json')}")


if __name__ == "__main__":
    main()
