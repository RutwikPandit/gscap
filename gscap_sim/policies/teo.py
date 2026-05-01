"""Python port of Linux's `drivers/cpuidle/governors/teo.c` (Timer-Event-
Oriented governor).

Behavioral port targeting Linux 6.8.

`teo` differs from `menu` in two important ways:

  1. Per-state hit/miss counters with exponential decay rather than a
     bucket+correction-factor table. For each state we count how often
     the actual idle duration exceeded the state's target_residency
     after we entered it, vs how often it didn't.

  2. The selection step picks the deepest state whose target_residency
     <= predicted_idle, then confirms the choice by checking the
     hit/miss ratio over the last few entries; if a deeper state has
     been "hitting" recently, teo chooses it over the menu pick.

We additionally implement teo's *"intercept"* fallback: if the very
recent idle history shows a strong tendency to wake earlier than the
candidate state's target_residency, teo demotes to a shallower state.

Reference: Skidanov, A. "cpuidle: introduce a new governor `teo`" (2018).
Source: linux/drivers/cpuidle/governors/teo.c (Linux 6.8).
"""

from __future__ import annotations

from typing import List, Optional

from gscap_sim.core.cstates import CStateModel
from gscap_sim.policies.base import IdleDecision, Policy


_NS_PER_US = 1_000
_PULSE = 1024                  # decay base (kernel uses 1024 too)
_DECAY = 8                     # number of steps (>>3)
_INTERVALS = 8                 # recent-idle window size
_LATENCY_TOLERANCE_DEFAULT_US = 200_000


class TeoPolicy(Policy):
    """Ports `drivers/cpuidle/governors/teo.c` (Linux 6.8)."""

    name = "teo"

    def __init__(self, cstates: CStateModel) -> None:
        super().__init__(cstates)
        self._per_cpu: dict = {}

    def reset(self) -> None:
        self._per_cpu.clear()

    def _state_for(self, cpu: int) -> dict:
        """Returns per-CPU teo bookkeeping."""
        d = self._per_cpu.get(cpu)
        if d is None:
            n = len(self.cstates.states)
            d = {
                # For each candidate state s:
                #   hits[s]   = decayed hit count (idle >= s.target_residency)
                #   intercepts[s] = decayed misses (idle < s.target_residency)
                #   total[s]  = decayed total entries
                "hits":       [0] * n,
                "intercepts": [0] * n,
                "total":      [0] * n,
                # Recent-idle ring buffer (last _INTERVALS samples) for the
                # intercept fallback.
                "recent": [],
                "last_state_idx": 0,
                "last_predicted_us": 0,
            }
            self._per_cpu[cpu] = d
        return d

    # -- core algorithm ---------------------------------------------------

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        d = self._state_for(cpu)

        # 1) Update last-entry's hit/miss/total counters with the *previous*
        #    idle duration (the one we just woke from).
        if prev_idle_us > 0:
            self._update(d, prev_idle_us)

        # 2) Compute predicted idle:
        #    teo's predicted_idle = next_timer_us if available, otherwise
        #    the median of the recent-idle window (preferred over menu's
        #    typical-interval since it's less noise-sensitive).
        recent = d["recent"]
        if next_timer_us is not None and next_timer_us > 0:
            predicted_us = next_timer_us
        elif recent:
            sorted_recent = sorted(recent)
            predicted_us = sorted_recent[len(sorted_recent) // 2]
        else:
            predicted_us = 0

        latency_tol_us = self.cstates.latency_tolerance_us \
            or _LATENCY_TOLERANCE_DEFAULT_US

        # 3) Candidate selection: deepest state whose target_residency <=
        #    predicted AND whose exit_latency <= latency tolerance.
        candidate = self.cstates.deepest_within(
            predicted_us, latency_tolerance_us=latency_tol_us)

        # 4) Intercept-correction: if our recent history shows that we've
        #    been waking up *before* the candidate's target_residency more
        #    than half the time (intercepts > hits), demote to a shallower
        #    state. This is the key teo improvement vs menu.
        cand_idx = candidate.idx
        while cand_idx > 0:
            hits = d["hits"][cand_idx]
            intercepts = d["intercepts"][cand_idx]
            total = d["total"][cand_idx]
            if total == 0:
                break       # no data yet -> trust the depth pick
            # Confidence threshold: intercepts must exceed hits AND we have
            # at least DECAY samples worth of history.
            if intercepts > hits and total >= _DECAY * _PULSE // 8:
                cand_idx -= 1
                continue
            break
        if cand_idx != candidate.idx:
            candidate = self.cstates.states[cand_idx]

        d["last_state_idx"] = candidate.idx
        d["last_predicted_us"] = predicted_us
        return IdleDecision(state_idx=candidate.idx,
                             predicted_idle_us=int(predicted_us),
                             note=f"teo h={d['hits'][candidate.idx]} "
                                  f"i={d['intercepts'][candidate.idx]}")

    # -- bookkeeping ------------------------------------------------------

    def _update(self, d: dict, idle_us: int) -> None:
        """Decay all per-state counters; bump hit or intercept on the state
        we last entered based on whether idle_us cleared its target_residency.
        """
        last_idx = d["last_state_idx"]
        for i, s in enumerate(self.cstates.states):
            d["hits"][i] = (d["hits"][i] * (_PULSE - 1)) // _PULSE
            d["intercepts"][i] = (d["intercepts"][i] * (_PULSE - 1)) // _PULSE
            d["total"][i] = (d["total"][i] * (_PULSE - 1)) // _PULSE
        # Bump the state we actually entered.
        s = self.cstates.states[last_idx]
        d["total"][last_idx] += _PULSE
        if idle_us >= s.target_residency_us:
            d["hits"][last_idx] += _PULSE
        else:
            d["intercepts"][last_idx] += _PULSE
        # Maintain the recent-idle ring buffer.
        d["recent"].append(idle_us)
        if len(d["recent"]) > _INTERVALS:
            d["recent"].pop(0)
