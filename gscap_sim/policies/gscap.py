"""G-SCAP: GPU-Sync-Aware Cpuidle Predictor.

Composes the Linux menu governor with extensions specified in
docs/GSCAP_FEATURE_SPEC.md:

  * Memory-mapped Activity Monitor (MAM): a per-CPU ring buffer of the
    last N idle window durations that *immediately followed a GPU sync
    event*. Default N=16; configurable via the `mam_size` parameter.

  * EMA over MAM tracks the typical post-sync idle window duration.

  * Predicted-Next-Wake (PNW) register: refreshed at every GPU sync event
    with the latest EMA. PNW is the prediction G-SCAP uses to clamp menu
    when the GPU was active recently.

  * Modified state selection: when the GPU was active in the recent past
    (`recent_gpu_sync_us`, default 200 ms), we EITHER
      (a) override menu's prediction with PNW if MAM has enough samples
          (>= 4) and CoV is moderate (< `cov_threshold`), OR
      (b) clamp menu's chosen state to the deepest one whose
          target_residency <= PNW (or to C3 if no PNW yet) -- a
          conservative GPU-sync-aware fallback.
    Otherwise, fall back to menu unchanged.
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Optional

from gscap_sim.core.cstates import CStateModel
from gscap_sim.core.events import Event, EventType
from gscap_sim.policies.base import IdleDecision
from gscap_sim.policies.menu import MenuPolicy


_RECENT_GPU_SYNC_US = 200_000     # 200 ms window: "GPU active recently"
_POST_SYNC_OBSERVATION_US = 400_000


class GscapPolicy(MenuPolicy):
    """MenuPolicy + MAM + PNW. Inherits all menu state per-CPU."""

    name = "gscap"

    def __init__(self, cstates: CStateModel,
                 mam_size: int = 16,
                 ema_alpha: float = 0.3,
                 cov_confidence_threshold: float = 1.5,
                 ema_noise_us: float = 0.0,
                 recent_gpu_sync_us: int = _RECENT_GPU_SYNC_US,
                 poll_period_us: int = 0) -> None:
        super().__init__(cstates)
        self.mam_size = mam_size
        self.ema_alpha = ema_alpha
        self.cov_threshold = cov_confidence_threshold
        self.ema_noise_us = ema_noise_us
        self.recent_gpu_sync_us = recent_gpu_sync_us
        # poll_period_us > 0 models a software polling signal extractor
        # (e.g., a kernel daemon reading nvidia-smi).  Each observed GPU
        # sync edge becomes visible to the policy only at the next
        # polling boundary, so `_last_gpu_sync_us` is ceil()-quantized.
        # Used by the decision-latency sweep to answer "is hardware
        # signal extraction necessary?".
        self.poll_period_us = max(0, int(poll_period_us))
        # Per-CPU G-SCAP state
        self._mam: Dict[int, List[int]] = {}
        self._ema: Dict[int, float] = {}
        self._pnw_us: Dict[int, float] = {}
        self._last_gpu_sync_us: int = -10_000_000
        self._stats = {"calls": 0, "gpu_recent": 0, "confident": 0,
                       "pnw_taken": 0, "clamp_taken": 0,
                       "menu_fallback": 0}

    def reset(self) -> None:
        super().reset()
        self._mam.clear()
        self._ema.clear()
        self._pnw_us.clear()
        self._last_gpu_sync_us = -10_000_000
        self._stats = {"calls": 0, "gpu_recent": 0, "confident": 0,
                       "pnw_taken": 0, "clamp_taken": 0,
                       "menu_fallback": 0}

    def notify(self, ev: Event) -> None:
        """Engine -> policy delivery for GPU events."""
        if ev.type in (EventType.GPU_SYNC, EventType.GPU_BUSY_END,
                       EventType.GPU_BUSY_START):
            t_visible = ev.t_us
            if self.poll_period_us > 0:
                # ceil-to-next-poll: signal becomes visible at the next
                # polling boundary after the actual edge.
                p = self.poll_period_us
                t_visible = ((ev.t_us + p - 1) // p) * p
            self._last_gpu_sync_us = t_visible
            for cpu, ema in self._ema.items():
                # Optional noise on the PNW snapshot (used by the predictor-
                # accuracy sweep to model imperfect PNW).
                pnw = ema
                if self.ema_noise_us:
                    import random
                    pnw = max(1.0, pnw + random.gauss(0.0, self.ema_noise_us))
                self._pnw_us[cpu] = pnw

    # -- override menu_select to consult MAM/PNW ---------------------------

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        # If the previous idle window followed a recent sync, fold it into MAM.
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
        mam = self._mam.get(cpu, [])
        confident = self._is_confident(mam)

        self._stats["calls"] += 1
        self._stats["gpu_recent"] += int(gpu_recent)
        self._stats["confident"] += int(confident)

        # Path A: confident PNW prediction overrides menu.
        if gpu_recent and confident:
            pnw_value = self._pnw_us.get(cpu) or self._ema.get(cpu)
            if pnw_value is not None:
                pnw = max(1.0, pnw_value)
                cs = self.cstates.deepest_within(
                    int(pnw),
                    latency_tolerance_us=self.cstates.latency_tolerance_us)
                self._state_for(cpu)["last_state_idx"] = cs.idx
                self._state_for(cpu)["needs_update"] = True
                self._stats["pnw_taken"] += 1
                return IdleDecision(state_idx=cs.idx,
                                    predicted_idle_us=int(pnw),
                                    note=f"gscap PNW={int(pnw)}us mam={len(mam)}")

        # Path B: GPU recently active but not enough MAM signal yet ->
        # menu chooses, then we CLAMP at C3 (forbid C6 right after a sync).
        # This implements the "be safe near GPU activity" half of G-SCAP.
        if gpu_recent:
            self._stats["clamp_taken"] += 1
            menu_dec = super().choose_state(t_us=t_us, cpu=cpu,
                                            prev_idle_us=prev_idle_us,
                                            next_timer_us=next_timer_us)
            c3_idx = self.cstates.by_name("C3").idx
            if menu_dec.state_idx > c3_idx:
                menu_dec.state_idx = c3_idx
                menu_dec.note += " [gscap-clamped-to-C3]"
            return menu_dec

        # Path C: GPU not active recently -> trust menu.
        self._stats["menu_fallback"] += 1
        return super().choose_state(t_us=t_us, cpu=cpu,
                                    prev_idle_us=prev_idle_us,
                                    next_timer_us=next_timer_us)

    def _is_confident(self, mam: List[int]) -> bool:
        """Coefficient of variation < threshold (low variance => confident)."""
        if len(mam) < 4:
            return False
        mean = statistics.fmean(mam)
        if mean <= 0:
            return False
        try:
            std = statistics.pstdev(mam)
        except statistics.StatisticsError:
            return False
        return (std / mean) < self.cov_threshold
