"""Command-line entry for gscap_sim.

Usage examples:
    python -m gscap_sim validate --workloads gan,gnn,rl,vllm,agentic
    python -m gscap_sim project  --policy gscap --baseline menu
    python -m gscap_sim sweep    predictor_accuracy mam_size hw_latency
    python -m gscap_sim report

Each subcommand dispatches to a thin function in the corresponding subpackage.
This module is intentionally a glue layer; logic lives elsewhere.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional


WORKLOADS = ("gan", "gnn", "rl", "vllm", "agentic")
POLICIES = ("menu", "schedutil", "performance", "powersave",
            "gscap", "gscap_se", "gscap_clamp_only", "gpu_recent_c3", "teo")
SWEEPS = ("predictor_accuracy", "mam_size", "hw_latency",
          "cost_model_sensitivity", "smart_exit")


def _add_validate(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("validate", help="Run sim vs measured; report MAPE.")
    p.add_argument("--workloads", default=",".join(WORKLOADS),
                   help=f"Comma-list. Default: {','.join(WORKLOADS)}")
    p.add_argument("--results_root", default="new_results",
                   help="Directory holding measured trial directories.")
    p.add_argument("--out", default="gscap_sim/outputs/validation",
                   help="Output directory for MAPE table + figures.")
    p.add_argument("--fit", action="store_true",
                   help="Re-fit (alpha, tau) per workload before validating.")


def _add_project(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("project", help="Project a policy's impact vs a baseline.")
    p.add_argument("--policy", choices=POLICIES, default="gscap")
    p.add_argument("--baseline", choices=POLICIES, default="menu")
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--results_root", default="new_results")
    p.add_argument("--out", default="gscap_sim/outputs/projections")


def _add_sweep(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("sweep", help="Run one or more design-space sweeps.")
    p.add_argument("sweeps", nargs="+", choices=SWEEPS)
    p.add_argument("--workloads", default=",".join(WORKLOADS))
    p.add_argument("--results_root", default="new_results")
    p.add_argument("--out", default="gscap_sim/outputs/sweeps")


def _add_report(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("report", help="Regenerate all standard report figures.")
    p.add_argument("--out", default="gscap_sim/outputs")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gscap_sim",
                                description="Trace-driven simulator for G-SCAP")
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_validate(sub)
    _add_project(sub)
    _add_sweep(sub)
    _add_report(sub)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    # Lazy imports keep stub-time import light and avoid hard-failing the CLI
    # before the implementation lands.
    if args.cmd == "validate":
        from gscap_sim.validate import pipeline as vp
        return vp.run(workloads=args.workloads.split(","),
                      results_root=args.results_root,
                      out_dir=args.out,
                      refit=args.fit)
    if args.cmd == "project":
        from gscap_sim.validate import pipeline as vp  # reuses the runner
        return vp.project(policy=args.policy,
                          baseline=args.baseline,
                          workloads=args.workloads.split(","),
                          results_root=args.results_root,
                          out_dir=args.out)
    if args.cmd == "sweep":
        from gscap_sim.sweep import grid as sg
        return sg.run(sweeps=args.sweeps,
                      workloads=args.workloads.split(","),
                      results_root=args.results_root,
                      out_dir=args.out)
    if args.cmd == "report":
        from gscap_sim.validate import report as vr
        from gscap_sim.sweep import report as sr
        rc1 = vr.regenerate(args.out + "/validation")
        rc2 = sr.regenerate(args.out + "/sweeps")
        return rc1 or rc2

    print(f"unknown command {args.cmd}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
