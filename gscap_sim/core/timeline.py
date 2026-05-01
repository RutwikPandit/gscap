"""Timeline = priority queue of `Event`s ordered by (t_us, type).

Used by the legacy flat-loop engine as the event store.  The primary
SimPy-based engine (`sim/simpy_engine.py`) uses SimPy's built-in
scheduling heap instead.

Backed by `heapq`. Operations:
    - push(event)
    - pop() -> next event (raises IndexError if empty)
    - peek() -> next event without removing (or None)
    - __len__, __bool__
"""

from __future__ import annotations

import heapq
from typing import List, Optional

from gscap_sim.core.events import Event


class Timeline:
    def __init__(self, events: Optional[List[Event]] = None) -> None:
        self._heap: List[Event] = list(events) if events else []
        if self._heap:
            heapq.heapify(self._heap)

    def push(self, ev: Event) -> None:
        heapq.heappush(self._heap, ev)

    def pop(self) -> Event:
        return heapq.heappop(self._heap)

    def peek(self) -> Optional[Event]:
        return self._heap[0] if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)
