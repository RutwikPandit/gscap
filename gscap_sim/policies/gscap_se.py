"""Smart-Exit + G-SCAP combined policy (`gscap_se`).

Architectural insight: G-SCAP's MAM/PNW infrastructure is designed to
*shorten* the predicted idle when the GPU was recently active. The same
hardware can also be used in the *opposite* direction: when MAM is
confident that the upcoming idle is long enough for C6 *and* the
predicted wake time is reliable, schedule an asynchronous hardware
pre-wake at `wake_predicted - exit_latency_us`. The core is awake by
the time the actual wake event fires, so the IPC penalty is overlapped
with the busy window.

Hardware cost beyond G-SCAP: one additional comparator per core that
fires a pre-wake pulse when the local timer reaches PNW - exit_latency.
No new state, no new MSR -- reuses the PNW register G-SCAP already
publishes.

The policy here marks confident-PNW entries with `pre_wake=True` and
relies on `gscap_sim/sim/metrics.py` to apply the discount.
"""

from __future__ import annotations

from typing import Optional

from gscap_sim.policies.base import IdleDecision
from gscap_sim.policies.gscap import GscapPolicy


class GscapSEPolicy(GscapPolicy):
    """G-SCAP + Smart Exit. Inherits MAM/PNW; adds pre-wake on confident path."""

    name = "gscap_se"

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        dec = super().choose_state(t_us=t_us, cpu=cpu,
                                   prev_idle_us=prev_idle_us,
                                   next_timer_us=next_timer_us)
        # G-SCAP's `note` includes "PNW=" when Path A (confident override)
        # fired. Those entries are eligible for Smart-Exit pre-wake because
        # the PNW prediction is reliable. The other paths (clamp, fallback)
        # do not get pre-wake -- by definition they are uncertain or are
        # entering shallower states where exit cost is small anyway.
        if "PNW=" in dec.note and dec.state_idx >= self.cstates.by_name("C3").idx:
            dec.pre_wake = True
            dec.note += " [smart-exit]"
        return dec
