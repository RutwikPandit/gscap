"""Tier 2 policy: ``gscap_clamp_only`` -- G-SCAP guardrail without PNW override.

Same MAM + EMA bookkeeping as ``gscap`` but skips Path A (the confident
PNW override).  Always uses Path B (clamp at C3 when GPU was recently
active) or Path C (menu unchanged).

Compared to ``gpu_recent_c3`` (Tier 1) this still maintains the predictor
state, so MAM/EMA observations *are* recorded -- but the predictor's
output is never *acted on*.  This isolates the value of the prediction
machinery: if ``gscap_clamp_only`` matches ``gscap_full`` on the Pareto,
then PNW prediction is dead weight on these workloads.
"""

from __future__ import annotations

from typing import Optional

from gscap_sim.policies.base import IdleDecision
from gscap_sim.policies.gscap import GscapPolicy
from gscap_sim.policies.menu import MenuPolicy


_POST_SYNC_OBSERVATION_US = 400_000


class GscapClampOnlyPolicy(GscapPolicy):
    """G-SCAP guardrail-only.  Inherits MAM/PNW bookkeeping; never calls Path A."""

    name = "gscap_clamp_only"

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        # MAM / EMA bookkeeping (same as parent's prelude).  We keep the
        # state so the predictor metrics (MAM occupancy, EMA value) remain
        # comparable between gscap_full and gscap_clamp_only.
        if prev_idle_us > 0 and \
                (t_us - self._last_gpu_sync_us) <= _POST_SYNC_OBSERVATION_US:
            mam = self._mam.setdefault(cpu, [])
            mam.append(prev_idle_us)
            if len(mam) > self.mam_size:
                mam.pop(0)
            prev_ema = self._ema.get(cpu, prev_idle_us)
            self._ema[cpu] = self.ema_alpha * prev_idle_us + \
                             (1 - self.ema_alpha) * prev_ema

        gpu_recent = (t_us - self._last_gpu_sync_us) <= self.recent_gpu_sync_us
        self._stats["calls"] += 1
        self._stats["gpu_recent"] += int(gpu_recent)

        # Path B: GPU recently active -> clamp at C3 (independent of PNW
        # confidence; this is the entire point of this tier).
        if gpu_recent:
            self._stats["clamp_taken"] += 1
            menu_dec = MenuPolicy.choose_state(self, t_us=t_us, cpu=cpu,
                                               prev_idle_us=prev_idle_us,
                                               next_timer_us=next_timer_us)
            c3_idx = self.cstates.by_name("C3").idx
            if menu_dec.state_idx > c3_idx:
                menu_dec.state_idx = c3_idx
                menu_dec.note += " [tier2-clamped-to-C3]"
            return menu_dec

        # Path C: GPU not recent -> trust menu.
        self._stats["menu_fallback"] += 1
        return MenuPolicy.choose_state(self, t_us=t_us, cpu=cpu,
                                       prev_idle_us=prev_idle_us,
                                       next_timer_us=next_timer_us)
