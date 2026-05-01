"""Tier 1 policy: ``gpu_recent_c3`` -- minimal accelerator-aware hint.

The simplest possible accelerator-aware idle policy:

  * If the GPU was active in the recent past (default 200 ms window),
    clamp the C-state pick to C3 (forbid C6).
  * Otherwise, defer to the Linux ``menu`` governor unchanged.

No SRAM, no MAM, no EMA, no PNW.  One bit of state -- "GPU edge in the
last N ms?" -- maintained from observed GPU sync events.

This policy is the falsifiability anchor for G-SCAP's claim that the
MAM/PNW machinery carries information.  If ``gpu_recent_c3`` captures
most of the Pareto improvement that ``gscap_full`` achieves, then the
predictor is not justified -- a 1-bit accelerator-recent hint suffices.
That outcome is itself an architectural insight worth reporting.
"""

from __future__ import annotations

from typing import Optional

from gscap_sim.core.cstates import CStateModel
from gscap_sim.core.events import Event, EventType
from gscap_sim.policies.base import IdleDecision
from gscap_sim.policies.menu import MenuPolicy


_RECENT_GPU_WINDOW_US = 200_000   # 200 ms; matches gscap default


class GpuRecentC3Policy(MenuPolicy):
    """Linux ``menu`` governor + a single ``recent GPU edge`` bit."""

    name = "gpu_recent_c3"

    def __init__(self, cstates: CStateModel,
                 recent_gpu_window_us: int = _RECENT_GPU_WINDOW_US,
                 poll_period_us: int = 0) -> None:
        super().__init__(cstates)
        self.recent_gpu_window_us = recent_gpu_window_us
        # See gscap.py: poll_period_us > 0 models software-polled signal
        # extraction; each GPU edge becomes visible at the next poll tick.
        self.poll_period_us = max(0, int(poll_period_us))
        self._last_gpu_sync_us: int = -10_000_000
        self._stats = {"calls": 0, "gpu_recent": 0,
                       "clamp_taken": 0, "menu_fallback": 0}

    def reset(self) -> None:
        super().reset()
        self._last_gpu_sync_us = -10_000_000
        self._stats = {"calls": 0, "gpu_recent": 0,
                       "clamp_taken": 0, "menu_fallback": 0}

    def notify(self, ev: Event) -> None:
        if ev.type in (EventType.GPU_SYNC,
                       EventType.GPU_BUSY_END,
                       EventType.GPU_BUSY_START):
            t_visible = ev.t_us
            if self.poll_period_us > 0:
                p = self.poll_period_us
                t_visible = ((ev.t_us + p - 1) // p) * p
            self._last_gpu_sync_us = t_visible

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        dec = super().choose_state(t_us=t_us, cpu=cpu,
                                   prev_idle_us=prev_idle_us,
                                   next_timer_us=next_timer_us)
        self._stats["calls"] += 1
        gpu_recent = (t_us - self._last_gpu_sync_us) <= self.recent_gpu_window_us
        if gpu_recent:
            self._stats["gpu_recent"] += 1
            c3_idx = self.cstates.by_name("C3").idx
            if dec.state_idx > c3_idx:
                self._stats["clamp_taken"] += 1
                dec.state_idx = c3_idx
                dec.note += " [tier1-clamped-to-C3]"
        else:
            self._stats["menu_fallback"] += 1
        return dec
