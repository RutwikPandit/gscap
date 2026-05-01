"""Pareto frontier: runtime improvement vs idle-energy cost across the
4-tier mechanism hierarchy.

For each workload we run the c6on synthesized timeline through:

    Tier 0 -- menu              (Linux baseline; reference point)
    Tier 1 -- gpu_recent_c3     (single-bit accelerator-recent hint)
    Tier 2 -- gscap_clamp_only  (G-SCAP guardrail; no PNW override)
    Tier 3 -- gscap             (full MAM/EMA/PNW)
    Tier 4 -- gscap_se          (+ Smart-Exit pre-wake)

We compute, vs the menu baseline:
    runtime_improvement_pct = 100 * (rt_menu - rt_tier) / rt_menu
    idle_energy_delta_pct   = 100 * (e_tier - e_menu)  / e_menu

Plot convention:
    +x axis  = runtime improvement (%) -- right is better
    -y axis  = idle-energy increase (%) -- DOWN is worse

Each subplot is one workload.  Points are tiers; the Pareto frontier
(top-right is best -- maximize runtime, minimize energy increase) is
traced as a dashed line.

Outputs:
    gscap_sim/outputs/projections/pareto.csv
    gscap_sim/outputs/projections/pareto.png
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.policies.gpu_recent_c3 import GpuRecentC3Policy
from gscap_sim.policies.gscap import GscapPolicy
from gscap_sim.policies.gscap_clamp_only import GscapClampOnlyPolicy
from gscap_sim.policies.gscap_se import GscapSEPolicy
from gscap_sim.policies.menu import MenuPolicy
from gscap_sim.sim.engine import EngineConfig, simulate
from gscap_sim.trace import loader
from gscap_sim.trace.synthesize import synthesize_timeline
from gscap_sim.validate.fitting import fit_all


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
OUT_DIR = Path(__file__).resolve().parent / "projections"


# Tier ordering matters for the Pareto frontier and for the legend.
TIERS: List[Tuple[str, str, type]] = [
    ("tier0_menu",            "menu",             MenuPolicy),
    ("tier1_gpu_recent_c3",   "gpu_recent_c3",    GpuRecentC3Policy),
    ("tier2_clamp_only",      "gscap_clamp_only", GscapClampOnlyPolicy),
    ("tier3_gscap_full",      "gscap_full",       GscapPolicy),
    ("tier4_gscap_se",        "gscap_se",         GscapSEPolicy),
]

WORKLOADS = ("gan", "gnn", "rl", "vllm")


def _run_one(events, cstates, cost, pol_cls, n_cpus):
    pol = pol_cls(cstates)
    metrics = simulate(events, EngineConfig(
        cstates=cstates, policy=pol, cost=cost,
        cap_idx=cstates.deepest.idx, total_cpus=n_cpus))
    return {
        "ipc_penalty_us":   metrics.ipc_penalty_us,
        "idle_energy_J":    metrics.aggregate_idle_energy_J(),
        "c6_us":            metrics.aggregate_residency_us("C6"),
        "c3_us":            metrics.aggregate_residency_us("C3"),
        "pc6_us":           metrics.pc6_residency_us,
        "c6_entries":       metrics.c6_entries,
        "bad_c6_entries":   metrics.bad_c6_entries,
        "bad_c6_rate":      metrics.bad_c6_rate,
        "pre_wake_exits":   metrics.pre_wake_exits,
        "full_penalty_exits": metrics.full_penalty_exits,
    }


def collect() -> List[dict]:
    """Run every (workload, tier) combination on the c6on baseline timeline."""
    cstates = CStateModel.from_yaml(CONFIG_DIR / "v100_cstates.yaml")
    fitted = fit_all(list(WORKLOADS), project_root=".")
    rows: List[dict] = []

    for w in WORKLOADS:
        cfg_path = CONFIG_DIR / "workloads" / f"{w}.yaml"
        if not cfg_path.exists():
            print(f"[pareto] skip {w}: no config")
            continue
        wcfg = loader.load_workload_config(cfg_path)
        cost = fitted.get(w) or CostModel(
            alpha_ipc_max=wcfg["cost_model"]["alpha_ipc_max"],
            tau_us=wcfg["cost_model"]["tau_us"])
        trials_by_cfg = loader.load_all_trials(wcfg, project_root=".")
        ref_trials = trials_by_cfg.get("c6on") or next(iter(trials_by_cfg.values()), [])
        if not ref_trials:
            print(f"[pareto] skip {w}: no c6on trials")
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

        per_tier = {}
        for tier_id, tier_label, pol_cls in TIERS:
            per_tier[tier_id] = _run_one(events, cstates, cost, pol_cls, n_cpus)

        e_menu = per_tier["tier0_menu"]["idle_energy_J"]
        rt_menu = baseline_off + per_tier["tier0_menu"]["ipc_penalty_us"] / 1e6
        for tier_id, tier_label, _ in TIERS:
            m = per_tier[tier_id]
            rt = baseline_off + m["ipc_penalty_us"] / 1e6
            rows.append({
                "workload":              w,
                "tier_id":               tier_id,
                "tier_label":            tier_label,
                "runtime_s":             rt,
                "runtime_improvement_pct": 100.0 * (rt_menu - rt) / max(rt_menu, 1e-9),
                "idle_energy_J":         m["idle_energy_J"],
                "idle_energy_delta_pct": 100.0 * (m["idle_energy_J"] - e_menu)
                                         / max(e_menu, 1e-9),
                "c6_us":                 m["c6_us"],
                "c3_us":                 m["c3_us"],
                "pc6_us":                m["pc6_us"],
                "c6_entries":            m["c6_entries"],
                "bad_c6_entries":        m["bad_c6_entries"],
                "bad_c6_rate":           m["bad_c6_rate"],
                "pre_wake_exits":        m["pre_wake_exits"],
            })
            print(f"[pareto] {w}/{tier_label}: "
                  f"runtime={rt:.2f}s ({rows[-1]['runtime_improvement_pct']:+.2f}%) "
                  f"energy={m['idle_energy_J']:.1f}J ({rows[-1]['idle_energy_delta_pct']:+.1f}%) "
                  f"bad-C6={100*m['bad_c6_rate']:.1f}%")
    return rows


def write_csv(rows: List[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"[pareto] wrote {path}")


def _pareto_frontier(points: List[Tuple[float, float, str]]):
    """Return the Pareto-efficient subset.

    points: list of (energy_delta_pct, runtime_improvement_pct, label)
    A point dominates another if it has runtime_improvement_pct >= and
    idle_energy_delta_pct <= the other (i.e., faster *and* uses less energy).
    Returns the surviving points sorted by energy_delta_pct ascending.
    """
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier = []
    best_runtime = float("-inf")
    for e, r, lbl in pts:
        if r > best_runtime:
            frontier.append((e, r, lbl))
            best_runtime = r
    return frontier


def plot(rows: List[dict], out_path: Path) -> None:
    if not rows:
        print("[pareto] no rows; skipping plot")
        return
    by_workload: Dict[str, List[dict]] = {}
    for r in rows:
        by_workload.setdefault(r["workload"], []).append(r)

    workloads = [w for w in WORKLOADS if w in by_workload]
    n = len(workloads)
    if n == 0:
        return
    # Slide-friendly aspect: 4 panels in a 2x2 with a wide-short envelope
    # (slide content area is ~9 in wide x 4.3 in tall).
    cols = 2
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(10.0, 5.2),
                              constrained_layout=False)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    tier_colors = {
        "tier0_menu":          "#666666",
        "tier1_gpu_recent_c3": "#1f77b4",
        "tier2_clamp_only":    "#2ca02c",
        "tier3_gscap_full":    "#d62728",
        "tier4_gscap_se":      "#9467bd",
    }
    tier_markers = {
        "tier0_menu":          "o",
        "tier1_gpu_recent_c3": "s",
        "tier2_clamp_only":    "D",
        "tier3_gscap_full":    "*",
        "tier4_gscap_se":      "P",
    }

    # Annotation offsets (pt) per tier, to dodge overlaps. gpu_recent_c3
    # and gscap_clamp_only typically have identical (x, y) -- we collapse
    # them to a single "Tier 1+2" label.
    annot_offsets = {
        "tier0_menu":          (8, -10),
        "tier1_gpu_recent_c3": (8, 10),    # combined label below
        "tier2_clamp_only":    (8, -14),   # rendered but label suppressed
        "tier3_gscap_full":    (-50, -10),
        "tier4_gscap_se":      (-44, 8),
    }
    annot_text = {
        "tier0_menu":          "menu",
        "tier1_gpu_recent_c3": "Tier 1≡2",
        "tier2_clamp_only":    "",
        "tier3_gscap_full":    "gscap_full",
        "tier4_gscap_se":      "gscap_se",
    }

    for ax, w in zip(axes, workloads):
        wrows = by_workload[w]
        pts = [(r["idle_energy_delta_pct"], r["runtime_improvement_pct"],
                r["tier_id"], r["tier_label"]) for r in wrows]
        for x, y, tid, lbl in pts:
            ax.scatter(x, y, color=tier_colors.get(tid, "k"),
                       marker=tier_markers.get(tid, "x"),
                       s=110, edgecolor="black", linewidth=0.5,
                       zorder=3, label=lbl)
            txt = annot_text.get(tid, lbl)
            if txt:
                dx, dy = annot_offsets.get(tid, (6, 6))
                ax.annotate(txt, (x, y), xytext=(dx, dy),
                            textcoords="offset points",
                            fontsize=8, color="#333")
        front = _pareto_frontier([(p[0], p[1], p[3]) for p in pts])
        if len(front) >= 2:
            xs = [p[0] for p in front]
            ys = [p[1] for p in front]
            ax.plot(xs, ys, "--", color="#999999", lw=1.0,
                    zorder=2, label="Pareto frontier")
        ax.axhline(0, color="k", lw=0.3)
        ax.axvline(0, color="k", lw=0.3)
        ax.set_xlabel("idle-energy ∆ vs menu (%)", fontsize=9)
        ax.set_ylabel("runtime ∆ vs menu (%)", fontsize=9)
        ax.set_title(w, fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.22)
    # Hide unused axes
    for ax in axes[len(workloads):]:
        ax.axis("off")

    # one shared legend, top-left axis
    handles, labels = axes[0].get_legend_handles_labels()
    seen = set()
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.add(l))]
    fig.suptitle("Pareto frontier — runtime vs idle-energy across mechanism tiers",
                 fontsize=11, y=0.99)
    fig.legend([h for h, _ in uniq], [l for _, l in uniq],
               loc="upper center", ncol=len(uniq), fontsize=8,
               bbox_to_anchor=(0.5, 0.945), frameon=False,
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    # Add a right-side margin so 'Tier 1≡2' annotations don't clip.
    for ax in axes:
        if ax.has_data():
            x0, x1 = ax.get_xlim()
            pad = 0.10 * (x1 - x0) if (x1 - x0) > 0 else 0.5
            ax.set_xlim(x0, x1 + pad)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"[pareto] wrote {out_path}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = collect()
    write_csv(rows, OUT_DIR / "pareto.csv")
    plot(rows, OUT_DIR / "pareto.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
