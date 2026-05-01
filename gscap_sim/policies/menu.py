"""Python port of Linux 6.8 `drivers/cpuidle/governors/menu.c`.

Behavioral port (not source-line port). See MENU_PORT_NOTES.md for the
function-by-function mapping. All time arithmetic is in nanoseconds where
possible to mirror kernel conventions; we expose a microsecond API at
the boundary because the simulator's event timeline is in microseconds.

The port preserves:
    - `which_bucket` (12-bucket exponential with iowait split)
    - `performance_multiplier` (degenerates to 1 since iowait=0 in sim)
    - `get_typical_interval` (8-sample window with stddev filtering)
    - `menu_select` (the bucket-corrected next-timer prediction + state pick)
    - `menu_update` (leaky integrator on correction_factor)
"""

from __future__ import annotations

from typing import List, Optional

from gscap_sim.core.cstates import CStateModel
from gscap_sim.policies.base import IdleDecision, Policy


_NS_PER_US = 1_000
_USEC_PER_SEC = 1_000_000
_TICK_US = 1_000              # CONFIG_HZ=1000 default
_TICK_NS = _TICK_US * _NS_PER_US
_RESIDENCY_THRESHOLD_NS = 1_000   # see kernel gov.h
_UINT_MAX = 0xFFFF_FFFF
_KTIME_MAX_NS = 2 ** 62          # large finite stand-in for kernel KTIME_MAX


class MenuPolicy(Policy):
    """Ports drivers/cpuidle/governors/menu.c (Linux 6.8)."""

    name = "menu"

    BUCKETS = 12
    INTERVAL_SHIFT = 3
    INTERVALS = 1 << INTERVAL_SHIFT       # 8
    RESOLUTION = 1024
    DECAY = 8
    MAX_INTERESTING_NS = 50_000 * _NS_PER_US

    def __init__(self, cstates: CStateModel,
                 history_size: int = 8,
                 buckets: int = 12) -> None:
        super().__init__(cstates)
        # The kernel keeps per-CPU state via DEFINE_PER_CPU. The sim engine
        # invokes Policy on one CPU at a time but interleaves CPUs, so we
        # also keep a per-CPU dict of state.
        self._per_cpu = {}
        self.last_state_idx_default = 0

    def reset(self) -> None:
        self._per_cpu.clear()

    # -- helpers (port of menu.c functions) --------------------------------

    @staticmethod
    def _which_bucket(duration_ns: int, nr_iowaiters: int) -> int:
        """Ports menu.c:which_bucket."""
        bucket = MenuPolicy.BUCKETS // 2 if nr_iowaiters else 0
        if duration_ns < 10 * _NS_PER_US:
            return bucket
        if duration_ns < 100 * _NS_PER_US:
            return bucket + 1
        if duration_ns < 1_000 * _NS_PER_US:
            return bucket + 2
        if duration_ns < 10_000 * _NS_PER_US:
            return bucket + 3
        if duration_ns < 100_000 * _NS_PER_US:
            return bucket + 4
        return bucket + 5

    @staticmethod
    def _performance_multiplier(nr_iowaiters: int) -> int:
        """Ports menu.c:performance_multiplier."""
        return 1 + 10 * nr_iowaiters

    def _get_typical_interval(self, intervals: List[int]) -> int:
        """Ports menu.c:get_typical_interval. Returns _UINT_MAX if no signal.

        Inputs are microseconds (the kernel stores them in us).
        """
        thresh = _UINT_MAX
        while True:
            min_v, max_v, total, divisor = _UINT_MAX, 0, 0, 0
            for v in intervals:
                if v <= thresh:
                    total += v
                    divisor += 1
                    if v > max_v:
                        max_v = v
                    if v < min_v:
                        min_v = v
            if max_v == 0:
                return _UINT_MAX
            avg = total >> self.INTERVAL_SHIFT if divisor == self.INTERVALS \
                else total // divisor
            variance = 0
            for v in intervals:
                if v <= thresh:
                    diff = v - avg
                    variance += diff * diff
            variance = (variance >> self.INTERVAL_SHIFT
                        if divisor == self.INTERVALS
                        else variance // max(divisor, 1))
            # Accept when stddev is small relative to avg, OR variance small.
            if (avg * avg > variance * 36 and divisor * 4 >= self.INTERVALS * 3) \
               or variance <= 400:
                return avg
            if divisor * 4 <= self.INTERVALS * 3:
                return _UINT_MAX
            thresh = max_v - 1

    # -- per-CPU state ----------------------------------------------------

    def _state_for(self, cpu: int) -> dict:
        if cpu not in self._per_cpu:
            self._per_cpu[cpu] = {
                "needs_update": False,
                "next_timer_ns": 0,
                "bucket": 0,
                "correction_factor": [self.RESOLUTION * self.DECAY] * self.BUCKETS,
                "intervals": [0] * self.INTERVALS,
                "interval_ptr": 0,
                "last_state_idx": 0,
            }
        return self._per_cpu[cpu]

    # -- menu_select / menu_update ----------------------------------------

    def choose_state(self, t_us: int, cpu: int,
                     prev_idle_us: int = 0,
                     next_timer_us: Optional[int] = None) -> IdleDecision:
        """Ports menu.c:menu_select."""
        d = self._state_for(cpu)
        if d["needs_update"]:
            self._menu_update(cpu, prev_idle_us)
            d["needs_update"] = False

        nr_iow = 0   # IO-wait not synthesized
        latency_req_us = self.cstates.latency_tolerance_us

        # Predicted idle from typical-interval detector
        predicted_us = self._get_typical_interval(d["intervals"])
        predicted_ns = predicted_us * _NS_PER_US if predicted_us != _UINT_MAX \
            else _UINT_MAX

        if predicted_ns > _RESIDENCY_THRESHOLD_NS:
            timer_ns = (next_timer_us or 0) * _NS_PER_US
            d["next_timer_ns"] = timer_ns if timer_ns > 0 else _KTIME_MAX_NS
            d["bucket"] = self._which_bucket(d["next_timer_ns"], nr_iow)
            cf = d["correction_factor"][d["bucket"]]
            denom = self.RESOLUTION * self.DECAY * _NS_PER_US
            timer_corrected_ns = ((denom // 2 + d["next_timer_ns"] * cf) // denom) * _NS_PER_US
            predicted_ns = min(timer_corrected_ns, predicted_ns)
        else:
            d["next_timer_ns"] = _KTIME_MAX_NS
            d["bucket"] = self._which_bucket(_KTIME_MAX_NS, nr_iow)

        perf = self._performance_multiplier(nr_iow)
        interactivity_req_ns = predicted_ns // perf if predicted_ns > 0 else 0
        latency_req_ns = min(latency_req_us * _NS_PER_US, interactivity_req_ns) \
            if interactivity_req_ns > 0 else latency_req_us * _NS_PER_US

        # Tick-stopped quirk: if predicted < TICK, fall back to next_timer.
        if predicted_ns < _TICK_NS and d["next_timer_ns"] < _KTIME_MAX_NS:
            predicted_ns = d["next_timer_ns"]

        # Clamp before converting to int (avoid overflow on KTIME_MAX path)
        predicted_ns = min(predicted_ns, _KTIME_MAX_NS)
        predicted_us_eff = int(predicted_ns // _NS_PER_US)
        latency_req_us_eff = int(latency_req_ns // _NS_PER_US)
        cs = self.cstates.deepest_within(predicted_us_eff,
                                         latency_tolerance_us=latency_req_us_eff)
        d["last_state_idx"] = cs.idx
        d["needs_update"] = True
        return IdleDecision(state_idx=cs.idx,
                            predicted_idle_us=predicted_us_eff,
                            note=f"menu pred={predicted_us_eff}us bucket={d['bucket']}")

    def _menu_update(self, cpu: int, measured_us: int) -> None:
        """Ports menu.c:menu_update."""
        d = self._state_for(cpu)
        target = self.cstates.states[d["last_state_idx"]]
        measured_ns = measured_us * _NS_PER_US
        target_lat_ns = target.exit_latency_us * _NS_PER_US

        # Subtract exit latency (or halve, per kernel comment)
        if measured_ns > 2 * target_lat_ns:
            measured_ns -= target_lat_ns
        else:
            measured_ns //= 2

        # Cap at next_timer (kernel: "make sure coefficients do not exceed unity")
        if d["next_timer_ns"] and measured_ns > d["next_timer_ns"]:
            measured_ns = d["next_timer_ns"]

        # Leaky-integrator update of correction_factor[bucket]
        new_factor = d["correction_factor"][d["bucket"]]
        new_factor -= new_factor // self.DECAY
        if d["next_timer_ns"] and measured_ns < self.MAX_INTERESTING_NS:
            new_factor += (self.RESOLUTION * measured_ns) // d["next_timer_ns"]
        else:
            new_factor += self.RESOLUTION
        d["correction_factor"][d["bucket"]] = int(new_factor)

        # Push into rolling intervals[] window (in microseconds)
        d["intervals"][d["interval_ptr"]] = max(1, measured_us)
        d["interval_ptr"] = (d["interval_ptr"] + 1) % self.INTERVALS
