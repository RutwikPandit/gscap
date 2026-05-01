"""Sweep harness for the 3 mandatory G-SCAP design-space studies.

    predictor_accuracy: vary EMA noise in microseconds -> recovered improvement
    mam_size:           vary ring-buffer N -> minimum hardware footprint
    hw_latency:         scale C-state exit latencies -> future-HW projection

Optional (Sunday stretch):
    cost_model_sensitivity: vary fitted (alpha, tau) by +/- 50%

Each sweep writes a CSV under `out_dir/sweep_<name>.csv` and a PNG with the
same stem.
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CState, CStateModel
from gscap_sim.policies.gscap import GscapPolicy
from gscap_sim.policies.gscap_se import GscapSEPolicy
from gscap_sim.policies.menu import MenuPolicy
from gscap_sim.policies.teo import TeoPolicy
from gscap_sim.sim.engine import EngineConfig, simulate
from gscap_sim.trace import loader
from gscap_sim.trace.synthesize import synthesize_timeline


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def run(sweeps: List[str],
        workloads: List[str],
        results_root: str = "new_results",
        out_dir: str = "gscap_sim/outputs/sweeps") -> int:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    cstates = CStateModel.from_yaml(CONFIG_DIR / "v100_cstates.yaml")
    # Use the per-workload refit alpha (same one used in `validate --fit` and
    # `project`) so sweeps reflect the calibrated cost model.
    from gscap_sim.validate.fitting import fit_all
    fitted = fit_all(workloads, project_root=".")
    workload_packs = []
    for w in workloads:
        cfg_path = CONFIG_DIR / "workloads" / f"{w}.yaml"
        if not cfg_path.exists():
            print(f"[sweep] skip {w}: no config")
            continue
        wcfg = loader.load_workload_config(cfg_path)
        cost = fitted.get(w) or CostModel(
            alpha_ipc_max=wcfg["cost_model"]["alpha_ipc_max"],
            tau_us=wcfg["cost_model"]["tau_us"])
        trials_by_cfg = loader.load_all_trials(wcfg, project_root=".")
        ref_trials = trials_by_cfg.get("c6on") or next(iter(trials_by_cfg.values()), [])
        if not ref_trials:
            print(f"[sweep] skip {w}: no c6on trials loaded")
            continue
        events = synthesize_timeline(
            ref_trials[0],
            gpu_busy_threshold_pct=wcfg.get("gpu_busy_threshold_pct", 5))
        workload_packs.append((w, ref_trials[0], events, cost))

    if not workload_packs:
        print("[sweep] no workloads loaded; abort")
        return 1

    for s in sweeps:
        method = {
            "predictor_accuracy": _sweep_predictor_accuracy,
            "mam_size":           _sweep_mam_size,
            "hw_latency":         _sweep_hw_latency,
            "cost_model_sensitivity": _sweep_cost_model_sensitivity,
            "smart_exit":         _sweep_smart_exit,
        }.get(s)
        if not method:
            print(f"[sweep] unknown sweep {s}")
            continue
        method(cstates, workload_packs, out_p)
    return 0


# -------- helpers ------------------------------------------------------

def _trial_cpus(trial) -> int:
    return max(len(getattr(trial, "cstate_delta", {}) or {}), 0)


def _baseline_runtime(cstates, events, cost, trial) -> Tuple[float, float]:
    """Return (menu_runtime_s, menu_idle_energy_J)."""
    metrics = simulate(events, EngineConfig(
        cstates=cstates, policy=MenuPolicy(cstates), cost=cost,
        cap_idx=cstates.deepest.idx, total_cpus=_trial_cpus(trial)))
    rt = trial.runtime_s + metrics.ipc_penalty_us / 1e6
    return rt, metrics.aggregate_idle_energy_J()


def _gscap_runtime(cstates, events, cost, trial,
                   policy_kwargs: dict) -> Tuple[float, float]:
    metrics = simulate(events, EngineConfig(
        cstates=cstates, policy=GscapPolicy(cstates, **policy_kwargs),
        cost=cost, cap_idx=cstates.deepest.idx,
        total_cpus=_trial_cpus(trial)))
    rt = trial.runtime_s + metrics.ipc_penalty_us / 1e6
    return rt, metrics.aggregate_idle_energy_J()


def _write_csv(rows: List[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"[sweep] wrote {path}")


def _line_chart(rows: List[dict], xkey: str, xlabel: str,
                ykey: str, ylabel: str,
                title: str, path: Path,
                group_key: str = "workload") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[sweep] matplotlib missing; skipping chart")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    series: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        try:
            x = float(r[xkey])
            y = float(r[ykey])
        except (KeyError, ValueError):
            continue
        series.setdefault(r[group_key], []).append((x, y))
    for name, pts in series.items():
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(0, color="k", lw=0.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[sweep] wrote {path}")


# -------- sweep 1: predictor accuracy --------------------------------

def _sweep_predictor_accuracy(cstates, workload_packs, out_p: Path) -> None:
    """Inject Gaussian noise into PNW updates; measure G-SCAP improvement."""
    noise_levels = (0, 50, 100, 200, 500, 1000, 2000, 5000)        # us
    rows = []
    for w, trial, events, cost in workload_packs:
        baseline_rt, _ = _baseline_runtime(cstates, events, cost, trial)
        for noise in noise_levels:
            gscap_rt, _ = _gscap_runtime(
                cstates, events, cost, trial,
                policy_kwargs={"ema_noise_us": noise})
            improvement = 100.0 * (baseline_rt - gscap_rt) / baseline_rt
            rows.append({
                "workload": w,
                "noise_us": noise,
                "menu_runtime_s": baseline_rt,
                "gscap_runtime_s": gscap_rt,
                "improvement_pct": improvement,
            })
            print(f"[sweep.predictor_accuracy] {w} noise={noise}us -> "
                  f"improve={improvement:+.2f}%")
    csv_p = out_p / "sweep_predictor_accuracy.csv"
    _write_csv(rows, csv_p)
    _line_chart(rows, "noise_us", "EMA noise (us)",
                "improvement_pct", "G-SCAP runtime improvement (%)",
                "Predictor accuracy sweep", out_p / "sweep_predictor_accuracy.png")


# -------- sweep 2: MAM size ------------------------------------------

def _sweep_mam_size(cstates, workload_packs, out_p: Path) -> None:
    sizes = (2, 4, 8, 16, 32, 64)
    rows = []
    for w, trial, events, cost in workload_packs:
        baseline_rt, _ = _baseline_runtime(cstates, events, cost, trial)
        for n in sizes:
            gscap_rt, _ = _gscap_runtime(
                cstates, events, cost, trial,
                policy_kwargs={"mam_size": n})
            improvement = 100.0 * (baseline_rt - gscap_rt) / baseline_rt
            rows.append({
                "workload": w,
                "mam_size": n,
                "menu_runtime_s": baseline_rt,
                "gscap_runtime_s": gscap_rt,
                "improvement_pct": improvement,
            })
            print(f"[sweep.mam_size] {w} N={n} -> improve={improvement:+.2f}%")
    csv_p = out_p / "sweep_mam_size.csv"
    _write_csv(rows, csv_p)
    _line_chart(rows, "mam_size", "MAM ring buffer size N",
                "improvement_pct", "G-SCAP runtime improvement (%)",
                "MAM size sweep", out_p / "sweep_mam_size.png")


# -------- sweep 3: hardware latency ----------------------------------

def _sweep_hw_latency(cstates, workload_packs, out_p: Path) -> None:
    """Scale C-state exit latencies to model future / older HW.

    We rebuild the CStateModel per scale; the engine uses it to pick
    deepest_within and to compute exit penalties via cost.alpha *
    state.exit_latency_us.
    """
    scales = (0.1, 0.3, 1.0, 3.0)
    rows = []
    for w, trial, events, cost in workload_packs:
        n_cpus = _trial_cpus(trial)
        for scale in scales:
            cs_scaled = _rescale_exit_latency(cstates, scale)
            menu_metrics = simulate(events, EngineConfig(
                cstates=cs_scaled, policy=MenuPolicy(cs_scaled), cost=cost,
                cap_idx=cs_scaled.deepest.idx, total_cpus=n_cpus))
            menu_rt = trial.runtime_s + menu_metrics.ipc_penalty_us / 1e6
            gscap_metrics = simulate(events, EngineConfig(
                cstates=cs_scaled, policy=GscapPolicy(cs_scaled), cost=cost,
                cap_idx=cs_scaled.deepest.idx, total_cpus=n_cpus))
            gscap_rt = trial.runtime_s + gscap_metrics.ipc_penalty_us / 1e6
            improvement = 100.0 * (menu_rt - gscap_rt) / menu_rt
            rows.append({
                "workload": w,
                "exit_latency_scale": scale,
                "menu_runtime_s": menu_rt,
                "gscap_runtime_s": gscap_rt,
                "improvement_pct": improvement,
            })
            print(f"[sweep.hw_latency] {w} scale={scale}x -> "
                  f"improve={improvement:+.2f}%")
    csv_p = out_p / "sweep_hw_latency.csv"
    _write_csv(rows, csv_p)
    _line_chart(rows, "exit_latency_scale", "C-state exit latency scale",
                "improvement_pct", "G-SCAP runtime improvement (%)",
                "Future-HW latency sweep", out_p / "sweep_hw_latency.png")


def _rescale_exit_latency(cstates: CStateModel, scale: float) -> CStateModel:
    new_states = []
    for s in cstates.states:
        new_states.append(CState(
            idx=s.idx, name=s.name,
            exit_latency_us=int(round(max(0, s.exit_latency_us * scale))),
            target_residency_us=s.target_residency_us,
            power_uW=s.power_uW,
            description=s.description,
        ))
    return CStateModel(states=new_states,
                       latency_tolerance_us=cstates.latency_tolerance_us,
                       safety_margin_gscap=cstates.safety_margin_gscap,
                       package_states=cstates.package_states)


# -------- sweep 4 (optional): cost model sensitivity ------------------

def _sweep_cost_model_sensitivity(cstates, workload_packs, out_p: Path) -> None:
    factors = (0.5, 0.75, 1.0, 1.25, 1.5)
    rows = []
    for w, trial, events, cost in workload_packs:
        for f in factors:
            scaled_cost = CostModel(alpha_ipc_max=cost.alpha_ipc_max * f,
                                     tau_us=cost.tau_us)
            menu_rt, _ = _baseline_runtime(cstates, events, scaled_cost, trial)
            gscap_rt, _ = _gscap_runtime(cstates, events, scaled_cost, trial,
                                         policy_kwargs={})
            improvement = 100.0 * (menu_rt - gscap_rt) / menu_rt
            rows.append({
                "workload": w,
                "alpha_factor": f,
                "menu_runtime_s": menu_rt,
                "gscap_runtime_s": gscap_rt,
                "improvement_pct": improvement,
            })
            print(f"[sweep.cost_model_sensitivity] {w} alpha*{f}x -> "
                  f"improve={improvement:+.2f}%")
    csv_p = out_p / "sweep_cost_model_sensitivity.csv"
    _write_csv(rows, csv_p)
    _line_chart(rows, "alpha_factor", "alpha scale factor",
                "improvement_pct", "G-SCAP runtime improvement (%)",
                "Cost-model sensitivity", out_p / "sweep_cost_model_sensitivity.png")


# -------- sweep 5: smart-exit (twin-policy showcase) ----------------

def _sweep_smart_exit(cstates, workload_packs, out_p: Path) -> None:
    """Compare menu / teo / gscap / gscap_se across exit-latency scales.

    Smart Exit's whole point is to *amortize* the IPC exit penalty by
    overlapping the wakeup with the busy window. Its advantage grows
    with `exit_latency_us`, so we sweep scales in {1.0, 2.0, 3.0} and
    report runtime improvement vs the menu baseline.
    """
    scales = (1.0, 2.0, 3.0)
    rows = []
    for w, trial, events, cost in workload_packs:
        n_cpus = _trial_cpus(trial)
        for scale in scales:
            cs_scaled = _rescale_exit_latency(cstates, scale)
            cap = cs_scaled.deepest.idx
            entries: Dict[str, dict] = {}
            for pname, pol_factory in (("menu",     lambda: MenuPolicy(cs_scaled)),
                                       ("teo",      lambda: TeoPolicy(cs_scaled)),
                                       ("gscap",    lambda: GscapPolicy(cs_scaled)),
                                       ("gscap_se", lambda: GscapSEPolicy(cs_scaled))):
                m = simulate(events, EngineConfig(
                    cstates=cs_scaled, policy=pol_factory(), cost=cost,
                    cap_idx=cap, total_cpus=n_cpus))
                rt = trial.runtime_s + m.ipc_penalty_us / 1e6
                entries[pname] = {
                    "runtime_s": rt,
                    "energy_J": m.aggregate_idle_energy_J(),
                    "pc6_us": m.pc6_residency_us,
                    "pre_wake_exits": m.pre_wake_exits,
                    "ipc_penalty_us": m.ipc_penalty_us,
                }
            menu_rt = entries["menu"]["runtime_s"]
            for pname, e in entries.items():
                rows.append({
                    "workload": w,
                    "exit_latency_scale": scale,
                    "policy": pname,
                    "runtime_s": e["runtime_s"],
                    "improvement_vs_menu_pct": 100.0 * (menu_rt - e["runtime_s"]) / max(menu_rt, 1e-9),
                    "energy_J": e["energy_J"],
                    "pc6_us": e["pc6_us"],
                    "pre_wake_exits": e["pre_wake_exits"],
                    "ipc_penalty_us": e["ipc_penalty_us"],
                })
            print(f"[sweep.smart_exit] {w} scale={scale}x: "
                  + ", ".join(f"{p}={(menu_rt-entries[p]['runtime_s'])/menu_rt*100:+.2f}%"
                              for p in ("teo", "gscap", "gscap_se")))
    csv_p = out_p / "sweep_smart_exit.csv"
    _write_csv(rows, csv_p)
    # Two charts: one per scale showing all 4 policies as bars per workload,
    # plus the conventional line chart by exit-latency scale for gscap_se.
    _line_chart(
        [r for r in rows if r["policy"] == "gscap_se"],
        "exit_latency_scale", "Exit-latency scale",
        "improvement_vs_menu_pct",
        "G-SCAP+SmartExit runtime improvement (%)",
        "Smart-Exit gain vs exit latency",
        out_p / "sweep_smart_exit.png")
