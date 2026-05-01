"""C-state model loaded from configs/v100_cstates.yaml.

The simulator references C-states by their `idx` (0..N-1, deepest highest)
and by name (POLL/C1/C1E/C3/C6). Each state carries:

    exit_latency_us       hardware exit latency
    target_residency_us   minimum residency to amortize exit cost
    power_uW              steady-state power while in this state

The microarchitectural cost of a C6 wakeup (IPC penalty + Backend Bound jump)
is NOT modeled here -- that lives in `core/cost_model.py` because it is
workload-dependent. This module models only the *hardware* state machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass(frozen=True)
class CState:
    name: str
    idx: int
    exit_latency_us: int
    target_residency_us: int
    power_uW: float
    description: str = ""

    def energy_uJ(self, duration_us: int) -> float:
        """Steady-state energy in this state for `duration_us`."""
        # power_uW * duration_us = uW * us = uJ * 1e-6 ... arithmetic is
        # actually power_uW * duration_us / 1_000_000 but we keep at this
        # scale to avoid loss; downstream divides as needed.
        return self.power_uW * duration_us / 1_000_000.0


@dataclass(frozen=True)
class PackageState:
    """A package-level c-state. Not chosen by policy directly; it is the
    intersection of every core being in a sufficiently deep state (C6) for
    long enough. Modeled post-hoc by the engine.
    """
    name: str
    exit_latency_us: int
    target_residency_us: int
    power_uW: float
    description: str = ""


class CStateModel:
    """Wraps the YAML config into queryable structures."""

    def __init__(self, states: List[CState], latency_tolerance_us: int,
                 safety_margin_gscap: float,
                 package_states: Optional[List[PackageState]] = None) -> None:
        self.states = sorted(states, key=lambda s: s.idx)
        self._by_name: Dict[str, CState] = {s.name: s for s in states}
        self.latency_tolerance_us = latency_tolerance_us
        self.safety_margin_gscap = safety_margin_gscap
        self.package_states: List[PackageState] = list(package_states or [])

    @classmethod
    def from_yaml(cls, path: Path | str) -> "CStateModel":
        with open(path) as f:
            d = yaml.safe_load(f)
        states = [CState(name=s["name"],
                         idx=int(s["idx"]),
                         exit_latency_us=int(s["exit_latency_us"]),
                         target_residency_us=int(s["target_residency_us"]),
                         power_uW=float(s["power_uW"]),
                         description=s.get("description", ""))
                  for s in d["states"]]
        package_states = [PackageState(name=p["name"],
                                       exit_latency_us=int(p["exit_latency_us"]),
                                       target_residency_us=int(p["target_residency_us"]),
                                       power_uW=float(p["power_uW"]),
                                       description=p.get("description", ""))
                          for p in d.get("package_states", [])]
        defaults = d.get("defaults", {})
        return cls(states=states,
                   latency_tolerance_us=int(defaults.get("latency_tolerance_us", 200_000)),
                   safety_margin_gscap=float(defaults.get("safety_margin_gscap", 1.5)),
                   package_states=package_states)

    def package_state_by_name(self, name: str) -> Optional[PackageState]:
        for ps in self.package_states:
            if ps.name == name:
                return ps
        return None

    @property
    def deepest(self) -> CState:
        return self.states[-1]

    def by_name(self, name: str) -> CState:
        return self._by_name[name]

    def deepest_within(self, predicted_us: int,
                       latency_tolerance_us: Optional[int] = None,
                       cap_idx: Optional[int] = None) -> CState:
        """Return deepest state s such that:
              target_residency(s) <= predicted_us
              AND exit_latency(s)   <= latency_tolerance_us
              AND s.idx             <= cap_idx (if provided)
        """
        lat_tol = latency_tolerance_us if latency_tolerance_us is not None \
            else self.latency_tolerance_us
        max_idx = cap_idx if cap_idx is not None else self.deepest.idx
        chosen = self.states[0]
        for s in self.states:
            if s.idx > max_idx:
                break
            if s.target_residency_us <= predicted_us and s.exit_latency_us <= lat_tol:
                chosen = s
        return chosen
