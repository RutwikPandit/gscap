"""IPC penalty model for C-state exits.

Wakeup from a deep C-state (C6 in particular) leaves the core's branch
predictors, TLBs, and L1 caches cold. The recovery is exponential in time;
we model it as

    penalty(T) = alpha * exp(-T / tau)

where:
    alpha   = max IPC penalty immediately post-wake (workload-dependent)
    tau     = recovery time constant (us); typically ~10x exit_latency

The integrated penalty over a busy window of length L_us, started from a
deep-state exit, is:

    sum_penalty = alpha * tau * (1 - exp(-L_us / tau))

The simulator reports an aggregate penalty over the whole trace. The cost
model is fit per workload by `validate/fitting.py` to minimize runtime MAPE
between simulator c6on/c6off predictions and measured.

`alpha` is constrained to [0, 0.20] (no workload's measured TMA shows > 12% IPC
loss). `tau` is constrained to [100, 10000] us (covers C3 fast-recovery up to
C6 slow-recovery).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Tuple


@dataclass
class CostModel:
    alpha_ipc_max: float    # 0.0 .. 0.20
    tau_us: float           # 100 .. 10_000

    def integrated_penalty_us(self, busy_us: int) -> float:
        """Total time-equivalent IPC penalty for a busy window of length busy_us
        starting immediately after a C6 exit. Returns extra microseconds the
        busy window effectively expands by.
        """
        if busy_us <= 0:
            return 0.0
        return self.alpha_ipc_max * self.tau_us * (1.0 - exp(-busy_us / self.tau_us))

    def penalty_at(self, t_after_exit_us: float) -> float:
        """Instantaneous IPC penalty fraction at time t after a C-state exit."""
        return self.alpha_ipc_max * exp(-t_after_exit_us / self.tau_us)

    def clamp(self) -> None:
        self.alpha_ipc_max = max(0.0, min(0.20, self.alpha_ipc_max))
        self.tau_us = max(100.0, min(10_000.0, self.tau_us))

    @classmethod
    def default(cls) -> "CostModel":
        return cls(alpha_ipc_max=0.06, tau_us=1500)

    def as_tuple(self) -> Tuple[float, float]:
        return (self.alpha_ipc_max, self.tau_us)
