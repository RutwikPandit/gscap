"""Loads measured trial directories into a uniform `MeasuredTrial` struct.

Two on-disk formats are supported:

(a) "3workloads_*" / "rl_2x2_*" / "vllm_cstate_*" trial dirs:
    cpu_freq_trace.txt   (whitespace-delimited columns)
    cpu_stat_trace.txt
    cstate_pre.json   cstate_post.json
    cstate_ts_trace.txt
    gpu_trace.csv
    perf_topdown.txt
    rapl_trace.txt
    run_summary.json     ({"elapsed_s", "workload", "cstate", "trial"})

(b) "pstate_experiments/" trial dirs (this project, Track A output):
    cpu_trace.csv         (cpu_sampler.py)
    cpu_freq_trace.csv    (cpu_freq_sampler.py)
    gpu_trace.csv
    rapl_trace.csv
    cstate_trace.csv
    cstate_pre.json   cstate_post.json
    perf_topdown.txt
    pstate_governor.txt
    start_time.txt    end_time.txt

Either layout produces the same `MeasuredTrial` shape so the simulator does
not need to care which is which.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MeasuredTrial:
    workload: str
    config: str                       # "c6on" / "c6off" / "schedutil_governor" / etc.
    trial_idx: int
    runtime_s: float
    # Per-CPU (state -> (delta_usage, delta_time_us)) computed from
    # cstate_post.json - cstate_pre.json
    cstate_delta: Dict[str, Dict[str, Tuple[int, int]]] = field(default_factory=dict)
    # GPU activity timeseries: (timestamp_s, util_pct, power_W) per sample
    gpu_samples: List[Tuple[float, float, float]] = field(default_factory=list)
    # CPU package power (RAPL): (timestamp_s, package_W) (single socket = pkg-0)
    rapl_pkg_W: List[Tuple[float, float]] = field(default_factory=list)
    # CPU frequency timeseries: (timestamp_s, freq_avg_khz)
    cpu_freq_khz: List[Tuple[float, float]] = field(default_factory=list)
    # Per-CPU utilization timeseries averaged across cores: (timestamp_s, util_pct)
    cpu_util_pct: List[Tuple[float, float]] = field(default_factory=list)
    # Per-interval TMA L1 metrics derived from perf_topdown.txt
    tma_intervals: List[Dict[str, float]] = field(default_factory=list)

    def aggregate_residency_us(self, state_name: str) -> int:
        """Total time spent in `state_name` across all CPUs over the trial."""
        total = 0
        for cpu, by_state in self.cstate_delta.items():
            if state_name in by_state:
                _usage, dt_us = by_state[state_name]
                total += dt_us
        return total

    def avg_gpu_util_pct(self) -> float:
        if not self.gpu_samples:
            return 0.0
        return float(np.mean([u for _, u, _ in self.gpu_samples]))

    def avg_rapl_pkg_W(self) -> float:
        if not self.rapl_pkg_W:
            return 0.0
        return float(np.mean([w for _, w in self.rapl_pkg_W]))


def load_trial(trial_dir: Path | str,
               workload: str,
               config: str,
               trial_idx: int) -> MeasuredTrial:
    """Load one trial directory into a MeasuredTrial."""
    p = Path(trial_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"trial dir not found: {p}")

    runtime_s = _load_runtime_s(p)
    cstate_delta = _load_cstate_delta(p)
    gpu = _load_gpu_csv(p / "gpu_trace.csv")
    rapl = _load_rapl(p)
    freq = _load_cpu_freq(p)
    util = _load_cpu_util(p)
    tma = _load_tma(p / "perf_topdown.txt")

    return MeasuredTrial(workload=workload, config=config, trial_idx=trial_idx,
                         runtime_s=runtime_s, cstate_delta=cstate_delta,
                         gpu_samples=gpu, rapl_pkg_W=rapl,
                         cpu_freq_khz=freq, cpu_util_pct=util,
                         tma_intervals=tma)


# ---------------------------------------------------------------------------
# Format-tolerant readers
# ---------------------------------------------------------------------------

def _load_runtime_s(p: Path) -> float:
    rs = p / "run_summary.json"
    if rs.exists():
        with open(rs) as f:
            d = json.load(f)
        if "elapsed_s" in d:
            return float(d["elapsed_s"])
        if "duration_s" in d:
            return float(d["duration_s"])
    st, en = p / "start_time.txt", p / "end_time.txt"
    if st.exists() and en.exists():
        s = float(open(st).read().strip())
        e = float(open(en).read().strip())
        return e - s
    return float("nan")


def _load_cstate_delta(p: Path) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Compute per-CPU per-state (delta_usage, delta_time_us) from pre/post.

    Tries JSON pre/post first. Falls back to .txt format used by rl_2x2_*
    trials: lines like `cpu0 state2 C1E time_us=259885821687 usage=6824918`.
    """
    pre_j = p / "cstate_pre.json"
    post_j = p / "cstate_post.json"
    if pre_j.exists() and post_j.exists():
        with open(pre_j) as f:
            a = json.load(f)
        with open(post_j) as f:
            b = json.load(f)
        return _delta_from_json(a, b)

    pre_t = p / "cstate_pre.txt"
    post_t = p / "cstate_post.txt"
    if pre_t.exists() and post_t.exists():
        a = _parse_cstate_txt(pre_t)
        b = _parse_cstate_txt(post_t)
        return _delta_from_json(a, b)

    return {}


def _delta_from_json(a: dict, b: dict) -> Dict[str, Dict[str, Tuple[int, int]]]:
    a_cpus = a.get("cpus", a)
    b_cpus = b.get("cpus", b)
    out: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for cpu in a_cpus:
        if cpu not in b_cpus:
            continue
        sub: Dict[str, Tuple[int, int]] = {}
        for state, vals in a_cpus[cpu].items():
            if state not in b_cpus[cpu]:
                continue
            v0, v1 = vals, b_cpus[cpu][state]
            t0 = int(v0.get("time_us", 0))
            t1 = int(v1.get("time_us", 0))
            u0 = int(v0.get("usage", 0))
            u1 = int(v1.get("usage", 0))
            sub[state] = (u1 - u0, t1 - t0)
        out[cpu] = sub
    return out


def _parse_cstate_txt(path: Path) -> dict:
    """Parse the rl_2x2_* style txt: 'cpu0 state2 C1E time_us=N usage=M'."""
    out: Dict[str, Dict[str, dict]] = {}
    line_re = re.compile(
        r"^(cpu\d+)\s+state\d+\s+(\S+)\s+time_us=(\d+)\s+usage=(\d+)\s*$")
    with open(path) as f:
        for line in f:
            m = line_re.match(line.strip())
            if not m:
                continue
            cpu, state, t_us, usage = m.group(1), m.group(2), m.group(3), m.group(4)
            out.setdefault(cpu, {})[state] = {"time_us": int(t_us),
                                              "usage": int(usage)}
    return out


def _load_gpu_csv(path: Path) -> List[Tuple[float, float, float]]:
    if not path.exists():
        return []
    out: List[Tuple[float, float, float]] = []
    with open(path) as f:
        rdr = csv.reader(f)
        header = next(rdr, None)
        if header is None:
            return out
        # Try to find the "utilization.gpu [%]" and "power.draw [W]" columns.
        idx_util, idx_power, idx_ts = None, None, None
        for i, h in enumerate(header):
            h = h.strip().lower()
            if "utilization.gpu" in h:
                idx_util = i
            elif "power.draw" in h:
                idx_power = i
            elif h in ("timestamp", " timestamp"):
                idx_ts = i
        if idx_util is None:
            return out
        for row in rdr:
            try:
                util = float(_strip_unit(row[idx_util]))
                power = float(_strip_unit(row[idx_power])) if idx_power is not None else 0.0
                ts = _parse_nv_ts(row[idx_ts]) if idx_ts is not None else 0.0
                out.append((ts, util, power))
            except (ValueError, IndexError):
                continue
    return out


def _strip_unit(s: str) -> str:
    return re.sub(r"[^\d\-\.eE]", "", s)


def _parse_nv_ts(s: str) -> float:
    # nvidia-smi format: "2026/04/20 02:05:58.410"
    import datetime
    s = s.strip()
    try:
        dt = datetime.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f")
        return dt.timestamp()
    except ValueError:
        return 0.0


def _load_rapl(p: Path) -> List[Tuple[float, float]]:
    """Load RAPL pkg-0 power timeseries from rapl_trace.{txt,csv}."""
    txt = p / "rapl_trace.txt"
    csvp = p / "rapl_trace.csv"
    if csvp.exists():
        return _load_rapl_csv(csvp)
    if txt.exists():
        return _load_rapl_txt(txt)
    return []


def _load_rapl_txt(path: Path) -> List[Tuple[float, float]]:
    """Sum package-0 + package-1 energy per timestamp.

    Two-socket Xeon hosts (this V100 box is one) report both
    intel-rapl:0/package-0 AND intel-rapl:1/package-1. Earlier code
    accepted only package-0 and silently dropped the second socket --
    EXPERIMENT_RESULTS.md reports "Package (both sockets)" totals so
    the simulator's measured-power column was undercounted by ~50%.
    Sum both per timestamp; non-package domains (DRAM, PSYS) are skipped.
    """
    # ts_ms -> total_energy_uj across all package-* domains
    by_ts: Dict[int, int] = {}
    with open(path) as f:
        next(f, None)
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                domain, name = parts[1], parts[2]
                # Accept either "intel-rapl:N" socket-roots or
                # "package-N" name labels. Reject DRAM, PSYS, GPU, etc.
                is_pkg = (
                    name.startswith("package-")
                    or (domain.startswith("intel-rapl:")
                        and ":" not in domain[len("intel-rapl:"):])
                )
                if not is_pkg:
                    continue
                t_ms = int(parts[0])
                e_uj = int(parts[-1])
                by_ts[t_ms] = by_ts.get(t_ms, 0) + e_uj
            except (ValueError, IndexError):
                continue
    pts = [(t / 1000.0, e) for t, e in sorted(by_ts.items())]
    return _energy_to_power(pts)


def _load_rapl_csv(path: Path) -> List[Tuple[float, float]]:
    """Read RAPL CSV, summing every package domain present.

    Three on-disk formats supported (auto-detected by column names):
      (a) legacy single-package energy:   pkg0_energy_uj | energy_uj
      (b) multi-package energy:           pkg0_energy_uj + pkg1_energy_uj + ...
      (c) agentic wide power schema:      power_W_package-0_intel-rapl:0,
                                          power_W_package-1_intel-rapl:1
    DRAM and PSYS columns are ignored. (a) and (b) are treated as energy
    (uJ) and converted to power; (c) is already in watts and bypasses the
    energy->power step.
    """
    out_power: List[Tuple[float, float]] = []
    pts_energy: List[Tuple[float, int]] = []
    with open(path) as f:
        rdr = csv.DictReader(f)
        # Discover schema once.
        cols = rdr.fieldnames or []
        power_cols = [c for c in cols
                      if c.startswith("power_W_package-")]
        energy_cols = [c for c in cols
                       if "package" in c.lower() and c.lower().endswith("energy_uj")]
        if not energy_cols:
            # legacy fallback names
            for k in ("pkg0_energy_uj", "energy_uj"):
                if k in cols:
                    energy_cols = [k]
                    break
        for row in rdr:
            try:
                t = float(row.get("timestamp_s") or row.get("timestamp") or 0)
                if power_cols:
                    p_W = sum(float(row[c]) for c in power_cols
                              if row.get(c) not in (None, ""))
                    out_power.append((t, p_W))
                elif energy_cols:
                    e_uj = sum(int(row[c]) for c in energy_cols
                               if row.get(c) not in (None, ""))
                    pts_energy.append((t, e_uj))
            except (ValueError, TypeError):
                continue
    if out_power:
        return out_power
    return _energy_to_power(pts_energy)


def _energy_to_power(pts: List[Tuple[float, int]]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for i in range(1, len(pts)):
        dt = pts[i][0] - pts[i-1][0]
        de = pts[i][1] - pts[i-1][1]
        if dt > 0 and de >= 0:
            out.append((pts[i][0], (de / 1_000_000.0) / dt))   # uJ->J / s = W
    return out


def _load_cpu_freq(p: Path) -> List[Tuple[float, float]]:
    csvp = p / "cpu_freq_trace.csv"
    if csvp.exists():
        out: List[Tuple[float, float]] = []
        with open(csvp) as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                try:
                    out.append((float(row["timestamp_s"]),
                                float(row["freq_avg_khz"])))
                except (KeyError, ValueError):
                    continue
        return out
    txtp = p / "cpu_freq_trace.txt"
    if txtp.exists():
        # legacy format: 'timestamp_ms cpu freq_khz' or similar
        out2: List[Tuple[float, float]] = []
        last_t, vals = -1.0, []
        with open(txtp) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3 or parts[0] == "timestamp_ms":
                    continue
                try:
                    t = int(parts[0]) / 1000.0
                    fk = int(parts[-1])
                    if last_t < 0:
                        last_t = t
                    if abs(t - last_t) < 1e-6:
                        vals.append(fk)
                    else:
                        out2.append((last_t, sum(vals) / len(vals)))
                        last_t = t
                        vals = [fk]
                except ValueError:
                    continue
        if vals:
            out2.append((last_t, sum(vals) / len(vals)))
        return out2
    return []


def _load_cpu_util(p: Path) -> List[Tuple[float, float]]:
    csvp = p / "cpu_trace.csv"
    if csvp.exists():
        out: List[Tuple[float, float]] = []
        with open(csvp) as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                try:
                    out.append((float(row["timestamp_s"]),
                                float(row["util_all"])))
                except (KeyError, ValueError):
                    continue
        return out
    return []


def _load_tma(path: Path) -> List[Dict[str, float]]:
    """Best-effort parse of perf_topdown.txt.

    Two flavors:
      (a) raw event counts (existing 3workloads runs) - returns per-interval
          dicts of {event_name: count}; downstream may compute IPC etc.
      (b) `perf stat -M TopdownL1` output - returns per-interval dicts of
          {metric_name: value}.
    """
    if not path.exists():
        return []
    rows: List[Dict[str, float]] = []
    cur: Dict[str, float] = {}
    cur_t: Optional[float] = None
    pat = re.compile(r"^\s*([\d\.]+)\s+([\d,\.]+)\s+(\S+)")
    pat_pct = re.compile(r"^\s*([\d\.]+)\s+([\d\.]+)\s*%\s+(.*)$")

    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            m = pat.match(line)
            if m:
                t = float(m.group(1))
                count = float(m.group(2).replace(",", ""))
                event = m.group(3)
                if cur_t is None:
                    cur_t = t
                if abs(t - cur_t) > 1e-6 and cur:
                    cur["_t_s"] = cur_t
                    rows.append(cur)
                    cur = {}
                    cur_t = t
                cur[event] = count
                continue
            m = pat_pct.match(line)
            if m:
                t = float(m.group(1))
                pct = float(m.group(2))
                metric = m.group(3).strip()
                if cur_t is None:
                    cur_t = t
                if abs(t - cur_t) > 1e-6 and cur:
                    cur["_t_s"] = cur_t
                    rows.append(cur)
                    cur = {}
                    cur_t = t
                cur[metric] = pct
    if cur:
        cur["_t_s"] = cur_t if cur_t is not None else 0.0
        rows.append(cur)
    return rows


def load_workload_config(workload_yaml: Path | str) -> dict:
    import yaml
    with open(workload_yaml) as f:
        return yaml.safe_load(f)


def load_all_trials(workload_cfg: dict,
                    project_root: Path | str = ".") -> Dict[str, List[MeasuredTrial]]:
    """Load all configured trial dirs for a workload, keyed by config name."""
    root = Path(project_root)
    out: Dict[str, List[MeasuredTrial]] = {}
    for cfg_name, dirs in workload_cfg.get("result_dirs", {}).items():
        trials: List[MeasuredTrial] = []
        for i, d in enumerate(dirs, start=1):
            full = root / d
            if not full.exists():
                continue
            try:
                trials.append(load_trial(full, workload_cfg["name"], cfg_name, i))
            except FileNotFoundError:
                continue
        out[cfg_name] = trials
    return out
