"""Lognormal / hyper-exponential fits over measured idle window distributions.

Stub. Needed only for higher-fidelity synthesis (Saturday PM if MAPE doesn't
hit on the simple lognormal model).
"""

from __future__ import annotations

import math
from typing import List, Tuple


def fit_lognormal(samples: List[float]) -> Tuple[float, float]:
    """Return (mu, sigma) of the lognormal fit on the input samples."""
    samples = [s for s in samples if s > 0]
    if len(samples) < 2:
        return (0.0, 1.0)
    log_s = [math.log(s) for s in samples]
    mu = sum(log_s) / len(log_s)
    var = sum((x - mu) ** 2 for x in log_s) / max(1, len(log_s) - 1)
    return (mu, math.sqrt(var))
