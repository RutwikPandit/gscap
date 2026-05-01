"""P-state model loaded from configs/v100_cpufreq.yaml.

Models cpufreq governor behavior at the (relatively coarse) granularity
required for runtime / power validation. Per-instruction frequency effects
on runtime are folded into a single multiplicative factor `runtime_scale`
relative to performance governor at f_max.

Power-vs-frequency model:
    P_pkg(f) = a + b * (f/1e9) + c * (f/1e9)^2

Coefficients are loaded from YAML and may be re-fit per workload by
`validate/fitting.py` once measured RAPL data is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class PStateModel:
    driver: str
    governors: List[str]
    freq_khz_min: int
    freq_khz_max: int
    turbo_enabled: bool
    freq_table_khz: List[int]
    a_W: float
    b_W_per_GHz: float
    c_W_per_GHz2: float
    governor_behavior: Dict[str, dict]

    @classmethod
    def from_yaml(cls, path: Path | str) -> "PStateModel":
        with open(path) as f:
            d = yaml.safe_load(f)
        pm = d["power_model"]
        return cls(driver=d["driver"],
                   governors=list(d["governors"]),
                   freq_khz_min=int(d["freq_khz_min"]),
                   freq_khz_max=int(d["freq_khz_max"]),
                   turbo_enabled=bool(d.get("turbo_enabled", False)),
                   freq_table_khz=[int(x) for x in d["freq_table_khz"]],
                   a_W=float(pm["a_W"]),
                   b_W_per_GHz=float(pm["b_W_per_GHz"]),
                   c_W_per_GHz2=float(pm["c_W_per_GHz2"]),
                   governor_behavior=dict(d.get("governor_behavior", {})))

    def freq_for_governor(self, governor: str, util_pct: float) -> int:
        """Predict scaling_cur_freq for the given governor + recent CPU util.

        Returns frequency in kHz, snapped to the nearest entry in freq_table.
        """
        behavior = self.governor_behavior.get(governor, {})
        if governor == "performance":
            target = self.freq_khz_max
        elif governor == "powersave":
            target = self.freq_khz_min
        elif governor == "schedutil":
            t = float(behavior.get("target_util_threshold_pct", 80))
            up = float(behavior.get("upscale_factor", 1.25))
            down = float(behavior.get("downscale_factor", 0.8))
            scale = up if util_pct >= t else down
            target = int(self.freq_khz_min + scale * util_pct / 100.0
                         * (self.freq_khz_max - self.freq_khz_min))
        else:
            target = self.freq_khz_max
        return self._snap(target)

    def _snap(self, freq_khz: int) -> int:
        return min(self.freq_table_khz, key=lambda f: abs(f - freq_khz))

    def power_at_freq_W(self, freq_khz: int) -> float:
        f_GHz = freq_khz / 1_000_000.0
        return self.a_W + self.b_W_per_GHz * f_GHz + self.c_W_per_GHz2 * (f_GHz ** 2)

    def runtime_scale(self, governor: str, util_pct: float,
                      baseline_governor: str = "performance") -> float:
        """Approximate runtime_scale relative to baseline_governor at typical util.

        > 1.0 means slower than baseline, < 1.0 means faster (only possible
        when baseline=powersave).
        """
        f_this = self.freq_for_governor(governor, util_pct)
        f_base = self.freq_for_governor(baseline_governor, util_pct)
        if f_this <= 0:
            return float("inf")
        return f_base / f_this
