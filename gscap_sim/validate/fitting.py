"""Per-workload fitting of the cost-model alpha coefficient.

Fit `alpha_ipc_max` (the time-equivalent IPC penalty per exit, used as
`alpha * exit_latency_us` per deep-state exit) by minimizing the runtime
MAPE between sim and measured across all configs of a given workload.

We only fit `alpha`. `tau_us` does not enter the per-exit penalty in the
current model (it's reserved for future, more sophisticated cost models).

Constrained search:
    alpha in [1e-5, 0.05]      (covers no-impact to ~5% per-exit IPC loss)

The fit runs the simulator for each candidate alpha across all configs of
the workload, computes total runtime MAPE, and returns the alpha with the
lowest MAPE.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.policies.menu import MenuPolicy
from gscap_sim.sim.engine import EngineConfig, simulate
from gscap_sim.trace import loader
from gscap_sim.trace.synthesize import synthesize_timeline


def fit_workload_cost(workload: str, project_root: str = ".",
                      grid: Tuple[float, ...] = (
                          0.0005, 0.001, 0.002, 0.003, 0.005, 0.008,
                          0.012, 0.018, 0.025, 0.035, 0.05, 0.075, 0.10)
                      ) -> Tuple[CostModel, float]:
    """Coarse grid-search over alpha. Returns (best_cost_model, best_runtime_mape).

    For each alpha:
        for each (config, trial[0]) in workload:
            run sim, get predicted runtime
        runtime_mape = mean(|pred - meas|/meas)
    """
    cfg_path = Path(project_root) / "gscap_sim" / "configs" / "workloads" / f"{workload}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"No workload config: {cfg_path}")
    wcfg = loader.load_workload_config(cfg_path)
    cstates = CStateModel.from_yaml(
        Path(project_root) / "gscap_sim" / "configs" / "v100_cstates.yaml")
    trials_by_cfg = loader.load_all_trials(wcfg, project_root=project_root)
    if not trials_by_cfg:
        raise RuntimeError(f"No trials loaded for {workload}")

    # Pre-synthesize one timeline per config to avoid recomputing per-alpha.
    timelines: Dict[str, list] = {}
    measured: Dict[str, float] = {}
    for cfg_name, trials in trials_by_cfg.items():
        if not trials:
            continue
        timelines[cfg_name] = synthesize_timeline(
            trials[0], gpu_busy_threshold_pct=wcfg.get("gpu_busy_threshold_pct", 5))
        measured[cfg_name] = trials[0].runtime_s

    # Establish a "no-deep-state" baseline runtime for this workload by taking
    # the c6off measurement (if available). This makes the runtime model honest:
    #   runtime_pred(cfg) = baseline_runtime + simulator_penalty(cfg)
    # so the c6on prediction is *not* trivially anchored to its own measurement.
    baseline_off = (measured.get("c6off")
                    or measured.get("c6off_pinned")
                    or min(measured.values()))

    best_alpha, best_mape = grid[0], float("inf")
    for alpha in grid:
        cost = CostModel(alpha_ipc_max=alpha, tau_us=wcfg["cost_model"]["tau_us"])
        mapes = []
        for cfg_name, events in timelines.items():
            policy = MenuPolicy(cstates)
            # c6off configs cap at C1E (not C3): see validate/pipeline.py
            # _cap_idx_for_config -- measured cstate_delta shows C1E
            # dominates and C3 is essentially zero on this V100 host.
            cap_idx = (cstates.by_name("C1E").idx
                       if cfg_name.startswith("c6off") else cstates.deepest.idx)
            metrics = simulate(events, EngineConfig(
                cstates=cstates, policy=policy, cost=cost, cap_idx=cap_idx))
            pred = baseline_off + metrics.ipc_penalty_us / 1e6
            mapes.append(abs(pred - measured[cfg_name]) / max(measured[cfg_name], 1e-9))
        mean_mape = sum(mapes) / len(mapes)
        if mean_mape < best_mape:
            best_mape, best_alpha = mean_mape, alpha

    return CostModel(alpha_ipc_max=best_alpha,
                     tau_us=wcfg["cost_model"]["tau_us"]), best_mape


def fit_all(workloads: List[str], project_root: str = ".") -> Dict[str, CostModel]:
    """Fit each workload independently. Returns dict of best CostModels."""
    out = {}
    for w in workloads:
        try:
            cm, mape = fit_workload_cost(w, project_root=project_root)
            print(f"[fit] {w}: alpha={cm.alpha_ipc_max:.4f} runtime_mape={mape*100:.1f}%")
            out[w] = cm
        except Exception as e:
            print(f"[fit] {w}: SKIP ({e})")
    return out
