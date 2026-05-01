"""SimPy-based simulation engine.

This module re-implements the trace-driven replay from `engine.py` on
top of the SimPy (https://simpy.readthedocs.io/) discrete-event
simulation framework.  SimPy provides:

  * A priority-queue event scheduler (`simpy.Environment`)
  * Deterministic virtual-clock advancement
  * Process-oriented modeling (generator-based coroutines)

We model trace replay as a SimPy process with explicit per-CPU state and GPU
activity as event injections into the environment. The behavior is identical
to the flat-loop engine (`engine.simulate`), but the SimPy foundation enables
future extensions:
  - Stochastic arrival-time models (exponential, Pareto)
  - Resource contention (shared PCU, shared LLC)
  - Co-simulation with GPU memory-controller models

The top-level entry point is `simulate_simpy()`, which has the same
signature and return type as `engine.simulate()`.
"""

from __future__ import annotations

from typing import Dict, List

import simpy

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.core.events import Event, EventType
from gscap_sim.policies.base import IdleDecision, Policy
from gscap_sim.sim.metrics import Metrics


class _CPUState:
    """Mutable per-CPU bookkeeping within a single simulation run."""
    __slots__ = ("idle_start_us", "state_idx", "last_idle_dur",
                 "last_idle_end_t", "decision")

    def __init__(self) -> None:
        self.idle_start_us: int = -1
        self.state_idx: int = 0
        self.last_idle_dur: int = 0
        self.last_idle_end_t: int = -1
        self.decision: IdleDecision | None = None


def simulate_simpy(events: List[Event], cfg) -> Metrics:
    """Run the trace-driven simulator using a SimPy environment.

    Parameters and return value are identical to `engine.simulate`.
    """
    from gscap_sim.sim.engine import EngineConfig  # avoid circular at module level

    env = simpy.Environment()
    metrics = Metrics(cstates=cfg.cstates, total_cpus=cfg.total_cpus)
    cpu_state: Dict[int, _CPUState] = {}
    c6_idx = (cfg.cstates.by_name("C6").idx
              if "C6" in cfg.cstates._by_name else -1)

    cfg.policy.reset()

    # Sort events by (t_us, type_int) to ensure deterministic scheduling.
    sorted_events = sorted(events, key=lambda e: (e.t_us, e.type_int))

    def _get_cpu(cpu: int) -> _CPUState:
        if cpu not in cpu_state:
            cpu_state[cpu] = _CPUState()
        return cpu_state[cpu]

    def _handle_idle_start(ev: Event):
        """Process an IDLE_START event."""
        cs = _get_cpu(ev.cpu)
        next_timer = ev.payload.get("planned_idle_us") if ev.payload else None
        decision = cfg.policy.choose_state(
            t_us=ev.t_us, cpu=ev.cpu,
            prev_idle_us=cs.last_idle_dur,
            next_timer_us=next_timer,
        )
        if cfg.cap_idx >= 0 and decision.state_idx > cfg.cap_idx:
            decision.state_idx = cfg.cap_idx
        cs.idle_start_us = ev.t_us
        cs.state_idx = decision.state_idx
        cs.decision = decision
        metrics.record_decision(ev.cpu, decision)
        if c6_idx >= 0 and decision.state_idx == c6_idx:
            metrics.on_c6_entry(ev.cpu, ev.t_us)

    def _handle_idle_end(ev: Event):
        """Process an IDLE_END event."""
        cs = _get_cpu(ev.cpu)
        if cs.idle_start_us < 0:
            return
        dur = ev.t_us - cs.idle_start_us
        cs.last_idle_dur = dur
        state = cfg.cstates.states[cs.state_idx]
        wake_count = (float(ev.payload.get("wake_count", 1.0))
                      if ev.payload else 1.0)
        busy_us = 0
        if cs.last_idle_end_t >= 0:
            busy_us = max(0, cs.idle_start_us - cs.last_idle_end_t)
        cs.last_idle_end_t = ev.t_us
        metrics.add_residency(ev.cpu, state, dur)
        metrics.add_idle_energy(ev.cpu, state, dur)
        if c6_idx >= 0 and state.idx == c6_idx:
            metrics.on_c6_exit(ev.cpu, ev.t_us)
        pre_wake = bool(getattr(cs.decision, "pre_wake", False)) if cs.decision else False
        metrics.record_exit(ev.cpu, state, dur, t_exit_us=ev.t_us,
                            cost=cfg.cost, wake_count=wake_count,
                            busy_us=busy_us, pre_wake=pre_wake)
        cs.idle_start_us = -1
        cs.decision = None

    def _handle_gpu(ev: Event):
        """Process a GPU notification event."""
        cfg.policy.notify(ev)

    # --- SimPy process: the event-replay driver ---

    def event_replay_process(env: simpy.Environment):
        """A single SimPy process that replays all trace events in order.

        Each event is scheduled at its `t_us` timestamp.  SimPy advances
        virtual time between events, maintaining the discrete-event
        simulation invariant that no time passes between simultaneous events.
        """
        prev_t = 0
        for ev in sorted_events:
            # Advance SimPy virtual clock to this event's timestamp.
            dt = ev.t_us - prev_t
            if dt > 0:
                yield env.timeout(dt)
            prev_t = ev.t_us

            # Dispatch by event type.
            if ev.type == EventType.IDLE_START:
                _handle_idle_start(ev)
            elif ev.type == EventType.IDLE_END:
                _handle_idle_end(ev)
            elif ev.type in (EventType.GPU_BUSY_START,
                             EventType.GPU_BUSY_END,
                             EventType.GPU_SYNC):
                _handle_gpu(ev)

    # Launch the replay process and run until completion.
    env.process(event_replay_process(env))
    env.run()

    metrics.finalize()
    return metrics
