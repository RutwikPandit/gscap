"""Decision-latency sweep over the current coarse GPU-recent signal.

We model a software-polled signal-extraction path by quantizing the
visible timestamp of every GPU sync edge to the next polling boundary
(`poll_period_us`).  At `poll_period_us = 0` the signal is delivered
with zero latency (true hardware path); at 100 ms the signal is at the
mercy of a slow daemon.

For each (workload, poll_period_us) we run two policies:
  * Tier 1 -- gpu_recent_c3   (the minimal-hint policy)
  * Tier 3 -- gscap_full      (the full predictor)

and report runtime improvement vs the menu baseline on the same trace.

Interpretation:
  * This sweep uses the policy's default 200 ms recent-GPU window. With such a
    coarse window, 10-100 ms polling can still observe the signal, so a flat
    curve should be read as "these workloads are easy for coarse detection,"
    not as proof that hardware is never needed.
  * The hardware question is better stressed by sweeping both polling period
    and the recent-GPU window down to sub-ms / few-ms values.

Outputs:
    gscap_sim/outputs/sweeps/decision_latency.csv
    gscap_sim/outputs/sweeps/decision_latency.png
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.policies.gpu_recent_c3 import GpuRecentC3Policy
from gscap_sim.policies.gscap import GscapPolicy
from gscap_sim.policies.menu import MenuPolicy
from gscap_sim.sim.engine import EngineConfig, simulate
from gscap_sim.trace import loader
from gscap_sim.trace.synthesize import synthesize_timeline
from gscap_sim.validate.fitting import fit_all


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "sweeps"

WORKLOADS = ("gan", "gnn", "rl", "vllm")
POLL_PERIODS_US = [0, 100, 1_000, 10_000, 100_000]   # 0, 100us, 1ms, 10ms, 100ms


def _sim_runtime_s(events, cstates, cost, policy, n_cpus, baseline_off):
    metrics = simulate(events, EngineConfig(
        cstates=cstates, policy=policy, cost=cost,
        cap_idx=cstates.deepest.idx, total_cpus=n_cpus))
    return baseline_off + metrics.ipc_penalty_us / 1e6


def collect() -> List[dict]:
    cstates = CStateModel.from_yaml(CONFIG_DIR / "v100_cstates.yaml")
    fitted = fit_all(list(WORKLOADS), project_root=".")
    rows: List[dict] = []
    for w in WORKLOADS:
        cfg_path = CONFIG_DIR / "workloads" / f"{w}.yaml"
        if not cfg_path.exists():
            continue
        wcfg = loader.load_workload_config(cfg_path)
        cost = fitted.get(w) or CostModel(
            alpha_ipc_max=wcfg["cost_model"]["alpha_ipc_max"],
            tau_us=wcfg["cost_model"]["tau_us"])
        trials_by_cfg = loader.load_all_trials(wcfg, project_root=".")
        ref_trials = trials_by_cfg.get("c6on") or next(iter(trials_by_cfg.values()), [])
        if not ref_trials:
            continue
        t0 = ref_trials[0]
        events = synthesize_timeline(
            t0, gpu_busy_threshold_pct=wcfg.get("gpu_busy_threshold_pct", 5))
        baseline_off = (
            sum(tr.runtime_s for tr in trials_by_cfg.get("c6off", [])
                if tr.runtime_s == tr.runtime_s)
            / max(1, len([tr for tr in trials_by_cfg.get("c6off", [])
                          if tr.runtime_s == tr.runtime_s]))
        ) if trials_by_cfg.get("c6off") else min(
            t.runtime_s for tlist in trials_by_cfg.values()
            for t in tlist if t.runtime_s == t.runtime_s)

        n_cpus = max(len(t0.cstate_delta), 0)

        # Menu reference (poll period doesn't matter for menu)
        rt_menu = _sim_runtime_s(events, cstates, cost,
                                 MenuPolicy(cstates), n_cpus, baseline_off)

        for p_us in POLL_PERIODS_US:
            for tier_id, tier_label, pol_cls in (
                ("tier1", "gpu_recent_c3", GpuRecentC3Policy),
                ("tier3", "gscap_full",    GscapPolicy),
            ):
                pol = pol_cls(cstates, poll_period_us=p_us)
                rt = _sim_runtime_s(events, cstates, cost, pol,
                                    n_cpus, baseline_off)
                impr = 100.0 * (rt_menu - rt) / max(rt_menu, 1e-9)
                rows.append({
                    "workload":         w,
                    "tier_id":          tier_id,
                    "tier_label":       tier_label,
                    "poll_period_us":   p_us,
                    "runtime_s":        rt,
                    "improvement_pct": impr,
                })
                print(f"[lat] {w}/{tier_label} poll={p_us:6d}us  "
                      f"rt={rt:.3f}s  impr={impr:+.3f}%")
    return rows


def plot(rows: List[dict], out_path: Path) -> None:
    by_w: Dict[str, List[dict]] = {}
    for r in rows:
        by_w.setdefault(r["workload"], []).append(r)
    workloads = [w for w in WORKLOADS if w in by_w]
    if not workloads:
        return
    n = len(workloads)
    cols = 2
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(10.0, 5.2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    tier_styles = {
        "tier1": ("#1f77b4", "s", "gpu_recent_c3 (Tier 1)"),
        "tier3": ("#d62728", "*", "gscap_full (Tier 3)"),
    }

    for ax, w in zip(axes, workloads):
        for tid in ("tier1", "tier3"):
            xs = [r["poll_period_us"] for r in by_w[w] if r["tier_id"] == tid]
            ys = [r["improvement_pct"] for r in by_w[w] if r["tier_id"] == tid]
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            xs = [xs[i] for i in order]
            ys = [ys[i] for i in order]
            color, marker, label = tier_styles[tid]
            # Replace 0 with 1 us for log-scale plotting (display only).
            xs_plot = [max(1, x) for x in xs]
            ax.plot(xs_plot, ys, marker=marker, color=color, lw=1.4,
                    markersize=8, markeredgecolor="black",
                    markeredgewidth=0.4, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("polling period (µs)  [1 = hardware path]", fontsize=9)
        ax.set_ylabel("runtime ∆ vs menu (%)", fontsize=9)
        ax.set_title(w, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, which="both")
        ax.axhline(0, color="k", lw=0.3)
    for ax in axes[len(workloads):]:
        ax.axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    seen = set()
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.add(l))]
    fig.suptitle("Decision-latency sweep -- current 200 ms GPU-recent window",
                 fontsize=11, y=0.99)
    fig.legend([h for h, _ in uniq], [l for _, l in uniq],
               loc="upper center", ncol=2, fontsize=9,
               bbox_to_anchor=(0.5, 0.945), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[lat] wrote {out_path}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect()
    if rows:
        with open(OUT_DIR / "decision_latency.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            for r in rows:
                wr.writerow(r)
        print(f"[lat] wrote {OUT_DIR / 'decision_latency.csv'}")
    plot(rows, OUT_DIR / "decision_latency.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
