"""Event-driven simulation engine built on SimPy.

Single-pass replay over a synthesized timeline. For each event:

    IDLE_START      -> ask the policy what state to enter for this CPU
    IDLE_END        -> credit residency to the chosen state on this CPU
    GPU_BUSY_START  -> mark GPU active (used by gscap policy via notify())
    GPU_BUSY_END    -> mark GPU idle (used by gscap policy via notify())
    GPU_SYNC        -> notify policy directly (gscap MAM observation)

The engine accumulates per-state residency (per CPU), tracks the *previous*
idle window length per CPU (to feed back to the menu/teo style predictors),
and computes total CPU energy + IPC penalty using the cost model.

The simulation is powered by the SimPy discrete-event framework which
provides deterministic event scheduling and virtual-clock advancement.
The primary implementation lives in `simpy_engine.py`; this module provides
the legacy flat-loop fallback and the unified `simulate()` entry point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.core.events import Event, EventType
from gscap_sim.core.timeline import Timeline
from gscap_sim.policies.base import IdleDecision, Policy
from gscap_sim.sim.metrics import Metrics


@dataclass
class EngineConfig:
    cstates: CStateModel
    policy: Policy
    cost: CostModel
    cap_idx: int = -1                  # -1 means no cap; else clamps state_idx
    debug: bool = False
    # Total cores in the package. Used to decide when the package can enter
    # PC6 (every core simultaneously in C6). If unknown (= -1), PC6 tracking
    # is skipped and metrics.pc6_residency_us stays 0.
    total_cpus: int = -1
    # Use SimPy-based engine (default). Set False to use legacy flat-loop.
    use_simpy: bool = True


def simulate(events: List[Event], cfg: EngineConfig) -> Metrics:
    """Run the simulator on a flat list of events. Returns final Metrics.

    By default this delegates to the SimPy-based engine
    (`simpy_engine.simulate_simpy`).  Pass `cfg.use_simpy = False`
    to fall back to the legacy flat-loop implementation.
    """
    if cfg.use_simpy:
        from gscap_sim.sim.simpy_engine import simulate_simpy
        return simulate_simpy(events, cfg)

    # --- Legacy flat-loop implementation (kept for validation) ---
    tl = Timeline(events)
    metrics = Metrics(cstates=cfg.cstates, total_cpus=cfg.total_cpus)

    # Per-CPU state
    last_idle_start: Dict[int, int] = {}
    last_state_idx: Dict[int, int] = {}
    last_idle_dur: Dict[int, int] = {}
    # Per-CPU IdleDecision so the matching IDLE_END can read THIS CPU's
    # decision flags (pre_wake, etc.) instead of `metrics.decisions[-1]`,
    # which is the last *global* decision and gets contaminated whenever
    # CPUs are interleaved (P1.2 review fix).
    last_decision: Dict[int, IdleDecision] = {}
    # Track the busy duration that just ended at this IDLE_START (= time
    # since the last IDLE_END on the same CPU). Used by the tau-aware
    # cost model to discount the IPC penalty when the busy window is
    # short (insufficient time to lose much IPC anyway).
    last_idle_end_t: Dict[int, int] = {}

    cfg.policy.reset()
    c6_idx = cfg.cstates.by_name("C6").idx if "C6" in cfg.cstates._by_name else -1

    while tl:
        ev = tl.pop()
        if ev.type == EventType.IDLE_START:
            # Oracle next-timer hint: use the upcoming idle duration if
            # the synthesizer attached it (it usually does). Without this
            # cue, menu has no upper bound on its prediction and picks
            # state[0] until 8+ samples warm up the typical-interval
            # detector. With it, menu's bucket+correction_factor pipeline
            # behaves like a real kernel where the next timer is known.
            next_timer = ev.payload.get("planned_idle_us") if ev.payload else None
            decision = cfg.policy.choose_state(
                t_us=ev.t_us, cpu=ev.cpu,
                prev_idle_us=last_idle_dur.get(ev.cpu, 0),
                next_timer_us=next_timer,
            )
            # Clamp by cap_idx (e.g., c6off configs cap at C3).
            if cfg.cap_idx >= 0 and decision.state_idx > cfg.cap_idx:
                decision.state_idx = cfg.cap_idx
            last_idle_start[ev.cpu] = ev.t_us
            last_state_idx[ev.cpu] = decision.state_idx
            last_decision[ev.cpu] = decision
            metrics.record_decision(ev.cpu, decision)
            # PC6 tracking: if entering C6 and total_cpus is known, bump.
            if c6_idx >= 0 and decision.state_idx == c6_idx:
                metrics.on_c6_entry(ev.cpu, ev.t_us)
        elif ev.type == EventType.IDLE_END:
            t_start = last_idle_start.pop(ev.cpu, None)
            state_idx = last_state_idx.pop(ev.cpu, 0)
            if t_start is None:
                continue
            dur = ev.t_us - t_start
            last_idle_dur[ev.cpu] = dur
            state = cfg.cstates.states[state_idx]
            wake_count = float(ev.payload.get("wake_count", 1.0)) if ev.payload else 1.0
            # Compute the busy window that ENDED at this IDLE_START -- that
            # is the time over which the cold-cache IPC penalty actually
            # accumulated. Pass to record_exit so the tau model can discount.
            busy_us = 0
            prev_end = last_idle_end_t.get(ev.cpu)
            if prev_end is not None:
                busy_us = max(0, t_start - prev_end)
            last_idle_end_t[ev.cpu] = ev.t_us
            metrics.add_residency(ev.cpu, state, dur)
            metrics.add_idle_energy(ev.cpu, state, dur)
            # PC6 tracking: leaving C6 closes the window.
            if c6_idx >= 0 and state.idx == c6_idx:
                metrics.on_c6_exit(ev.cpu, ev.t_us)
            # Pre-wake flag from THIS CPU's decision (not the last global
            # decision). With interleaved CPUs the previous code could
            # attribute another CPU's pre_wake flag to this exit.
            this_dec = last_decision.pop(ev.cpu, None)
            pre_wake = bool(getattr(this_dec, "pre_wake", False)) if this_dec else False
            metrics.record_exit(ev.cpu, state, dur, t_exit_us=ev.t_us,
                                cost=cfg.cost, wake_count=wake_count,
                                busy_us=busy_us, pre_wake=pre_wake)
        elif ev.type in (EventType.GPU_BUSY_START, EventType.GPU_BUSY_END,
                         EventType.GPU_SYNC):
            cfg.policy.notify(ev)

    metrics.finalize()
    return metrics
