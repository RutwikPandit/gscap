"""Synthesize an event timeline from aggregate per-trial measurements.

The per-event ftrace is not available, so we synthesize idle windows from
the cstate_pre/post deltas using a STRETCHED-SUBSAMPLING strategy:

  * For each (CPU, state-source), we generate `n = min(usage, MAX)` *macro
    idle windows*, where each window represents `usage/n` real windows.
  * Each macro window has duration `total_residency / n`, so the sum of
    macro-window durations on a CPU equals the measured wall-clock idle
    time on that CPU.
  * Macro-window durations are jittered by a lognormal so menu's history
    sees variation, but the mean is preserved.
  * Macro windows from different states are interleaved (round-robin
    weighted by remaining count) so menu's typical-interval-detector and
    bucket history see a realistic mix.

This gives us a sim timeline whose total simulated time matches the
measured trial wall time, which means GPU sync events derived from
`gpu_trace.csv` align temporally with CPU idle windows -- crucial for the
G-SCAP policy to see `recent_gpu_sync` triggers on the right windows.

No `scale_factor` is needed in metrics: durations *are* the real residency.

Each IDLE_START event carries:
    payload["state_hint"]      original state where this window's duration came from
    payload["planned_idle_us"] upcoming idle duration (next-timer hint to menu)
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

from gscap_sim.core.events import Event, EventType
from gscap_sim.trace.loader import MeasuredTrial


# Cap so the engine doesn't process tens of millions of events.
MAX_ENTRIES_PER_CPU_PER_STATE = 200


def synthesize_idle_windows(trial: MeasuredTrial,
                            cpu_filter: Optional[List[str]] = None,
                            seed: int = 0,
                            sigma_lognormal: float = 0.8,
                            max_entries_per_cpu_state:
                            int = MAX_ENTRIES_PER_CPU_PER_STATE) -> List[Event]:
    """Produce IDLE_START/IDLE_END pairs for the given trial."""
    rng = random.Random(seed)
    out: List[Event] = []
    for cpu, by_state in trial.cstate_delta.items():
        if cpu_filter and cpu not in cpu_filter:
            continue
        try:
            cpu_idx = int(cpu.replace("cpu", ""))
        except ValueError:
            continue

        per_state_samples: List[Tuple[str, List[int], float]] = []
        for state_name, (usage, dt_us) in by_state.items():
            if state_name == "POLL" or usage <= 0 or dt_us <= 0:
                continue
            n = min(usage, max_entries_per_cpu_state)
            wake_count = usage / n           # real wakes this macro-window aggregates
            macro_mean_us = max(1.0, dt_us / n)
            samples = _lognormal_at_mean(rng, macro_mean_us, n,
                                         sigma=sigma_lognormal)
            sum_s = sum(samples) or 1.0
            samples = [s * (dt_us / sum_s) for s in samples]
            per_state_samples.append((state_name,
                                      [int(max(1, d)) for d in samples],
                                      wake_count))

        if not per_state_samples:
            continue

        cur_t = 0
        ptrs = {name: 0 for name, _, _ in per_state_samples}
        remaining = {name: len(s) for name, s, _ in per_state_samples}
        sample_lookup = {name: (s, wc) for name, s, wc in per_state_samples}

        while any(remaining.values()):
            names = [n for n, r in remaining.items() if r > 0]
            if not names:
                break
            weights = [remaining[n] for n in names]
            chosen = rng.choices(names, weights=weights, k=1)[0]
            i = ptrs[chosen]
            samples_list, wake_count = sample_lookup[chosen]
            d = samples_list[i]
            out.append(Event.make(t_us=cur_t, etype=EventType.IDLE_START,
                                  cpu=cpu_idx,
                                  payload={"state_hint": chosen,
                                           "planned_idle_us": d,
                                           "wake_count": wake_count}))
            cur_t += d
            out.append(Event.make(t_us=cur_t, etype=EventType.IDLE_END,
                                  cpu=cpu_idx,
                                  payload={"wake_count": wake_count}))
            ptrs[chosen] = i + 1
            remaining[chosen] -= 1
    return out


def synthesize_gpu_events(trial: MeasuredTrial,
                          gpu_busy_threshold_pct: float = 5.0) -> List[Event]:
    """Detect GPU busy/idle edges from gpu_trace.csv samples."""
    out: List[Event] = []
    if not trial.gpu_samples:
        return out
    t0 = trial.gpu_samples[0][0]
    busy = False
    for ts, util, _ in trial.gpu_samples:
        rel_us = int((ts - t0) * 1_000_000)
        if util >= gpu_busy_threshold_pct and not busy:
            out.append(Event.make(t_us=rel_us, etype=EventType.GPU_BUSY_START, gpu=0))
            out.append(Event.make(t_us=rel_us, etype=EventType.GPU_SYNC, gpu=0))
            busy = True
        elif util < gpu_busy_threshold_pct and busy:
            out.append(Event.make(t_us=rel_us, etype=EventType.GPU_BUSY_END, gpu=0))
            out.append(Event.make(t_us=rel_us, etype=EventType.GPU_SYNC, gpu=0))
            busy = False
    return out


def synthesize_timeline(trial: MeasuredTrial,
                        gpu_busy_threshold_pct: float = 5.0,
                        cpu_filter: Optional[List[str]] = None,
                        seed: int = 0,
                        max_entries_per_cpu_state: int =
                        MAX_ENTRIES_PER_CPU_PER_STATE) -> List[Event]:
    idle = synthesize_idle_windows(trial, cpu_filter=cpu_filter, seed=seed,
                                   max_entries_per_cpu_state=max_entries_per_cpu_state)
    gpu = synthesize_gpu_events(trial, gpu_busy_threshold_pct=gpu_busy_threshold_pct)
    return sorted(idle + gpu, key=lambda e: (e.t_us, e.type_int))


def _lognormal_at_mean(rng: random.Random, mean: float, n: int,
                       sigma: float = 1.0) -> List[float]:
    """Draw `n` lognormal samples with the given target mean.

    Lognormal mean = exp(mu + sigma^2/2), so mu = log(mean) - sigma^2/2.
    """
    if n <= 0:
        return []
    mu = math.log(max(mean, 1.0)) - 0.5 * sigma * sigma
    return [max(1.0, rng.lognormvariate(mu, sigma)) for _ in range(n)]
