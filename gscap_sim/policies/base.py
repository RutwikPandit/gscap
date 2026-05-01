"""Base interface that every cpuidle policy must implement.

A `Policy` is invoked at every IDLE_START event by the engine. It must
return an `IdleDecision` describing which C-state to enter.

It may also receive `notify(event)` calls for other event types it has
opted into (e.g., GPU_SYNC for `gscap`). The base class no-ops these.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:  # avoid hard dep at import time
    from gscap_sim.core.cstates import CStateModel, CState
    from gscap_sim.core.events import Event


@dataclass
class IdleDecision:
    state_idx: int
    predicted_idle_us: int
    note: str = ""
    # Smart-Exit family: when True, the engine + metrics treat this exit
    # as overlapped with the next busy window via async hardware pre-wake.
    # The IPC penalty is discounted by metrics.PRE_WAKE_HIT_RATE.
    pre_wake: bool = False


class Policy:
    name: str = "base"

    def __init__(self, cstates: "CStateModel") -> None:
        self.cstates = cstates

    def reset(self) -> None:
        """Called at the start of each replay so the policy starts cold."""
        pass

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        """Decide which C-state to enter at this IDLE_START event."""
        raise NotImplementedError

    def notify(self, ev: "Event") -> None:
        """Optional hook for non-IDLE_START events (e.g. GPU_SYNC)."""
        return None
