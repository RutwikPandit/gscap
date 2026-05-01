"""Event types consumed by the simulation engine.

The simulator is event-driven. The timeline is a min-heap of `Event`
instances ordered by `t_us`. Events are produced by `trace/synthesize.py`
from measured per-CPU C-state and per-GPU activity samples, and consumed
by `sim/engine.py` which dispatches them to the active `Policy`.

Event semantics (one CPU + one GPU lane modelled as the typical V100 host):

| Type            | Producer                              | Consumer                                       |
|-----------------|---------------------------------------|------------------------------------------------|
| IDLE_START      | trace synth (CPU goes idle)           | engine -> policy.choose_state()                |
| IDLE_END        | trace synth (CPU wakes)               | engine accumulates residency in chosen state    |
| GPU_BUSY_START  | trace synth (GPU util crosses thresh) | gscap policy: emit GPU_SYNC into its MAM        |
| GPU_BUSY_END    | trace synth (GPU util drops)          | gscap policy: same                              |
| WAKEUP          | scheduled by IDLE_START + chosen dur  | engine fires IDLE_END                           |
| TIMER_TICK      | periodic (1 ms default)               | menu/teo: deadline-based prediction inputs       |
| GPU_SYNC        | gpu/uncore (synthesized at busy edge) | gscap MAM observation                           |

`payload` is policy-private; the engine treats it opaquely. Concrete
policies subclassing `Policy` know which keys to expect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, Optional


class EventType(IntEnum):
    """Lower int values fire first when timestamps tie.

    `IDLE_END` is intentionally < `IDLE_START` so that back-to-back idle
    windows (END at t == START at t) order END before START on the same
    CPU; otherwise the engine would overwrite the open IDLE_START before
    crediting residency for it.
    """
    IDLE_END = 1
    IDLE_START = 2
    WAKEUP = 3
    TIMER_TICK = 4
    GPU_BUSY_END = 5         # GPU edges after CPU edges at tie
    GPU_BUSY_START = 6
    GPU_SYNC = 7


@dataclass(order=True)
class Event:
    """One simulated event, ordered by (t_us, type) for stable replay."""
    t_us: int
    type_int: int                              # IntEnum value, used for ordering
    cpu: int = field(default=-1, compare=False)
    gpu: int = field(default=-1, compare=False)
    payload: Dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def type(self) -> EventType:
        return EventType(self.type_int)

    @classmethod
    def make(cls, t_us: int, etype: EventType, *, cpu: int = -1, gpu: int = -1,
             payload: Optional[Dict[str, Any]] = None) -> "Event":
        return cls(t_us=int(t_us),
                   type_int=int(etype),
                   cpu=cpu,
                   gpu=gpu,
                   payload=payload or {})

    def __repr__(self) -> str:
        return f"Event(t={self.t_us}us, {self.type.name}, cpu={self.cpu}, gpu={self.gpu})"
