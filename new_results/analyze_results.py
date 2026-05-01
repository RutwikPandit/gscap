#!/usr/bin/env python3
"""
analyze_results.py — Full analysis of 3workloads C-state experiment.

Reads all run directories under the experiment base and produces:
  1. Runtime summary (mean ± SD, t-test, Cohen's d) per workload
  2. RAPL CPU power per condition (package + sub-domains)
  3. GPU metrics per condition (power, temp, SM clock, mem clock)
  4. C-state residency per condition
  5. Perf TMA metrics per condition (IPC, frontend/backend bound proxies)
  6. C6 miss rate from ftrace

Usage:
    python3 analyze_results.py --exp_dir 3workloads_20260420_015125
"""

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
C6_THRESHOLD_US = 400   # Broadwell-EP target_residency
WAKE_STATE      = 4294967295

# ── Stats helpers ─────────────────────────────────────────────────────────────
def mean(v):  return sum(v) / len(v) if v else 0
def var(v):
    if len(v) < 2: return 0
    m = mean(v)
    return sum((x-m)**2 for x in v) / (len(v)-1)
def sd(v):    return math.sqrt(var(v))

def welch_t(a, b):
    na, nb = len(a), len(b)
    va, vb = var(a)/na, var(b)/nb
    denom = math.sqrt(va + vb)
    return (mean(a) - mean(b)) / denom if denom else 0

def welch_df(a, b):
    na, nb = len(a), len(b)
    va, vb = var(a)/na, var(b)/nb
    num = (va + vb)**2
    den = va**2/(na-1) + vb**2/(nb-1)
    return num/den if den else 1

def p_approx(t, df):
    # Cornish-Fisher normal approximation
    abst = abs(t)
    adj  = abst * math.sqrt(df / (df + abst*abst))
    # erfc approximation
    z = adj / math.sqrt(2)
    p_one = 0.5 * math.erfc(z)
    return 2 * p_one

def cohens_d(a, b):
    pooled = math.sqrt((var(a) + var(b)) / 2) if (var(a)+var(b)) > 0 else 1
    return abs(mean(a) - mean(b)) / pooled

# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_run_summary(run_dir):
    p = run_dir / "run_summary.json"
    if not p.exists(): return {}
    try:    return json.loads(p.read_text())
    except: return {}

def parse_rapl(run_dir):
    """Returns dict: category -> total_power_w (summed across sockets).
    Categories: 'package', 'dram', 'core', 'uncore'.
    Uses domain path as key to avoid merging two sockets' energy counters.
    """
    p = run_dir / "rapl_trace.txt"
    if not p.exists(): return {}
    # domain -> [(ts_ms, energy_uj)]
    series = defaultdict(list)
    try:
        with open(p) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 4 or parts[0] == "timestamp_ms": continue
                ts, domain, name, e_str = parts[0], parts[1], parts[2], parts[3]
                try:
                    series[(domain, name)].append((int(ts), int(e_str)))
                except: pass
    except: return {}

    # Compute per-domain mean power W from energy deltas
    domain_power = {}
    for (domain, name), readings in series.items():
        if len(readings) < 2: continue
        watts = []
        for i in range(1, len(readings)):
            ts1, e1 = readings[i-1]
            ts2, e2 = readings[i]
            dt = (ts2 - ts1) / 1000.0
            de = e2 - e1
            # Handle counter wraparound or reset
            if dt > 0.05 and 0 <= de < 1e12:
                watts.append(de / 1e6 / dt)
        if watts:
            domain_power[(domain, name)] = mean(watts)

    # Aggregate by category across sockets
    cats = defaultdict(float)
    for (domain, name), w in domain_power.items():
        depth = domain.count(":")  # intel-rapl:0 → depth=1, intel-rapl:0:0 → depth=2
        if depth == 1:
            cats["package"] += w
        elif depth == 2:
            n = name.lower()
            if   "dram" in n:   cats["dram"]   += w
            elif "uncore" in n: cats["uncore"] += w
            elif "core" in n:   cats["core"]   += w
            else:               cats[name]     += w

    return dict(cats)

def parse_gpu(run_dir):
    """Returns dict of mean values for gpu0."""
    p = run_dir / "gpu_trace.csv"
    if not p.exists(): return {}
    cols = {}
    rows = []
    try:
        with open(p) as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i == 0:
                    cols = {c.strip(): j for j, c in enumerate(row)}
                    continue
                rows.append([c.strip() for c in row])
    except: return {}

    def col_mean(name):
        idx = cols.get(name)
        if idx is None: return None
        vals = []
        for r in rows:
            if idx >= len(r): continue
            raw = r[idx].strip()
            # Strip unit suffixes: "40.02 W" → "40.02", "135 MHz" → "135", "0 %" → "0"
            num = raw.split()[0] if raw else raw
            try: vals.append(float(num))
            except: pass
        return mean(vals) if vals else None

    # nvidia-smi column names vary slightly — try common variants
    return {
        "util_pct":      col_mean("utilization.gpu [%]") or col_mean("utilization.gpu"),
        "mem_util_pct":  col_mean("utilization.memory [%]") or col_mean("utilization.memory"),
        "power_w":       col_mean("power.draw [W]") or col_mean("power.draw"),
        "power_limit_w": col_mean("power.limit [W]") or col_mean("power.limit"),
        "sm_clock_mhz":  col_mean("clocks.current.sm [MHz]") or col_mean("clocks.sm [MHz]") or col_mean("clocks.sm"),
        "mem_clock_mhz": col_mean("clocks.current.memory [MHz]") or col_mean("clocks.mem [MHz]") or col_mean("clocks.mem"),
        "temp_c":        col_mean("temperature.gpu") or col_mean("temperature.gpu [C]"),
        "temp_mem_c":    col_mean("temperature.memory") or col_mean("temperature.memory [C]"),
        "fan_pct":       col_mean("fan.speed [%]") or col_mean("fan.speed"),
    }

def parse_cstate(run_dir):
    """Returns residency % per state from pre/post snapshot delta."""
    pre_p  = run_dir / "cstate_pre.json"
    post_p = run_dir / "cstate_post.json"
    if not pre_p.exists() or not post_p.exists(): return {}
    try:
        pre  = json.loads(pre_p.read_text())
        post = json.loads(post_p.read_text())
    except: return {}

    total_time, state_time = 0, defaultdict(int)
    for cpu in pre["cpus"]:
        if cpu not in post["cpus"]: continue
        for state, pvals in pre["cpus"][cpu].items():
            if state not in post["cpus"][cpu]: continue
            delta_t = post["cpus"][cpu][state]["time_us"] - pvals["time_us"]
            if delta_t < 0: continue
            state_time[state] += delta_t
            total_time        += delta_t

    if total_time == 0: return {}
    return {s: t/total_time*100 for s, t in state_time.items()}

def parse_perf_topdown(run_dir):
    """Parse perf stat -I 1000 output. Returns mean of key counters."""
    p = run_dir / "perf_topdown.txt"
    if not p.exists(): return {}

    # perf -I output lines look like:
    #   1.000123456          123,456      cpu_clk_unhalted.thread
    counters = defaultdict(list)
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'): continue
                parts = line.split()
                if len(parts) < 3: continue
                try:
                    val_str = parts[1].replace(',', '')
                    val = float(val_str)
                    event = parts[2].lower()
                    counters[event].append(val)
                except: pass
    except: return {}

    avgs = {k: mean(v) for k, v in counters.items() if v}

    # Derived TMA Level 1 (Broadwell, 4-wide)
    slots = 4 * avgs.get("cpu_clk_unhalted.thread", 0)
    if slots > 0:
        frontend_bound  = avgs.get("idq_uops_not_delivered.core", 0) / slots * 100
        retiring        = avgs.get("uops_retired.retire_slots", 0) / slots * 100
        issued          = avgs.get("uops_issued.any", 0)
        retired         = avgs.get("uops_retired.retire_slots", 0)
        recovery        = avgs.get("int_misc.recovery_cycles", 0)
        bad_speculation = max(0, (issued - retired + 4*recovery) / slots * 100)
        backend_bound   = max(0, 100 - frontend_bound - retiring - bad_speculation)
        avgs["tma_frontend_bound_pct"]  = frontend_bound
        avgs["tma_retiring_pct"]        = retiring
        avgs["tma_bad_speculation_pct"] = bad_speculation
        avgs["tma_backend_bound_pct"]   = backend_bound

    # IPC
    cycles = avgs.get("cpu_clk_unhalted.thread", 0)
    instrs = avgs.get("instructions", 0)
    if cycles > 0:
        avgs["ipc"] = instrs / cycles

    # Memory stall fraction
    stalls_mem = avgs.get("cycle_activity.stalls_mem_any", 0)
    if cycles > 0:
        avgs["mem_stall_pct"] = stalls_mem / cycles * 100

    return avgs

def parse_ftrace_miss_rate(run_dir, cstate_cond):
    """Compute C6 miss rate from ftrace power:cpu_idle events."""
    p = run_dir / "ftrace_idle.txt"
    if not p.exists() or p.stat().st_size == 0: return {}

    FTRACE_RE = re.compile(
        r"^\s*\S+\s+\[\d+\]\s+\S+\s+(\d+\.\d+):\s+cpu_idle:\s+state=(\d+)\s+cpu_id=(\d+)"
    )
    events = []
    try:
        with open(p, errors="replace") as f:
            for line in f:
                m = FTRACE_RE.match(line)
                if m:
                    events.append((float(m.group(1)), int(m.group(2)), int(m.group(3))))
    except: return {}

    if not events: return {}

    # Pair enter/exit per CPU
    pending = {}
    idle_events = []
    for ts, state, cpu in events:
        if state == WAKE_STATE:
            if cpu in pending:
                enter_ts, enter_state = pending.pop(cpu)
                dur_us = (ts - enter_ts) * 1e6
                if dur_us > 0:
                    idle_events.append((enter_state, dur_us))
        else:
            pending[cpu] = (ts, state)

    if not idle_events: return {}

    total   = len(idle_events)
    qualify = [d for s, d in idle_events if d >= C6_THRESHOLD_US]
    c6_events = [d for s, d in idle_events if s == 4]

    result = {
        "total_idle_events": total,
        "n_qualifying":      len(qualify),
        "qualifying_pct":    len(qualify) / total * 100,
    }

    if cstate_cond == "c6off":
        # All qualifying events were missed (went to C1E instead)
        result["miss_rate_pct"] = len(qualify) / total * 100
        result["missed_events"] = len(qualify)
        # Duration histogram of C1E events
        c1e = [d for s, d in idle_events if s == 2]
        if c1e:
            result["c1e_avg_us"] = mean(c1e)
            result["c1e_max_us"] = max(c1e)
    else:
        # C6 on: false entry rate
        if c6_events:
            false_entries = sum(1 for d in c6_events if d < C6_THRESHOLD_US)
            result["c6_false_entry_pct"] = false_entries / len(c6_events) * 100
            result["c6_avg_us"]          = mean(c6_events)
            result["c6_max_us"]          = max(c6_events)
            result["n_c6_events"]        = len(c6_events)

    return result

# ── Main analysis ─────────────────────────────────────────────────────────────

def analyze_experiment(exp_dir: Path):
    run_dirs = sorted([d for d in exp_dir.iterdir() if d.is_dir()])

    # Group by workload and condition
    data = defaultdict(lambda: defaultdict(list))  # workload -> cond -> [metrics]

    for run_dir in run_dirs:
        name = run_dir.name  # e.g. GAN_c6off_trial1
        parts = name.split("_")
        if len(parts) < 3: continue
        workload = parts[0]
        cond     = parts[1]  # c6off or c6on

        summary  = parse_run_summary(run_dir)
        rapl     = parse_rapl(run_dir)
        gpu      = parse_gpu(run_dir)
        cstate   = parse_cstate(run_dir)
        perf     = parse_perf_topdown(run_dir)
        miss     = parse_ftrace_miss_rate(run_dir, cond)

        elapsed = summary.get("elapsed_s", None)

        data[workload][cond].append({
            "elapsed_s": elapsed,
            "rapl":      rapl,
            "gpu":       gpu,
            "cstate":    cstate,
            "perf":      perf,
            "miss":      miss,
        })

    results = {}
    for workload, conds in data.items():
        off_runs = conds.get("c6off", [])
        on_runs  = conds.get("c6on",  [])
        if not off_runs or not on_runs: continue

        # Runtimes
        off_times = [r["elapsed_s"] for r in off_runs if r["elapsed_s"]]
        on_times  = [r["elapsed_s"] for r in on_runs  if r["elapsed_s"]]

        t_stat = welch_t(off_times, on_times) if len(off_times) > 1 else 0
        df     = welch_df(off_times, on_times) if len(off_times) > 1 else 1
        p_val  = p_approx(t_stat, df)
        cd     = cohens_d(off_times, on_times)

        delta_s   = mean(off_times) - mean(on_times)
        delta_pct = delta_s / mean(off_times) * 100 if off_times else 0

        # RAPL — average across trials, sum package domains
        def avg_rapl(runs, domain):
            vals = [r["rapl"].get(domain, 0) for r in runs if r["rapl"].get(domain)]
            return mean(vals) if vals else None

        # GPU — average across trials
        def avg_gpu(runs, key):
            vals = [r["gpu"].get(key) for r in runs if r["gpu"].get(key) is not None]
            return mean(vals) if vals else None

        # C-state residency — average across trials
        def avg_cstate(runs, state):
            vals = [r["cstate"].get(state, 0) for r in runs]
            return mean(vals)

        # Perf TMA — average across trials
        def avg_perf(runs, key):
            vals = [r["perf"].get(key) for r in runs if r["perf"].get(key) is not None]
            return mean(vals) if vals else None

        # Miss rate — average across trials
        def avg_miss(runs, key):
            vals = [r["miss"].get(key) for r in runs if r["miss"].get(key) is not None]
            return mean(vals) if vals else None

        def avg_rapl_cat(runs, cat):
            vals = [r["rapl"].get(cat) for r in runs if r["rapl"].get(cat)]
            return mean(vals) if vals else None

        results[workload] = {
            "n_trials":     len(off_runs),
            "runtime": {
                "off_mean": mean(off_times), "off_sd": sd(off_times), "off_trials": off_times,
                "on_mean":  mean(on_times),  "on_sd":  sd(on_times),  "on_trials":  on_times,
                "delta_s":   delta_s,
                "delta_pct": delta_pct,
                "t_stat":    t_stat,
                "p_value":   p_val,
                "cohens_d":  cd,
                "significant": p_val < 0.05,
            },
            "rapl": {
                "pkg_off_w":    avg_rapl_cat(off_runs, "package"),
                "pkg_on_w":     avg_rapl_cat(on_runs,  "package"),
                "dram_off_w":   avg_rapl_cat(off_runs, "dram"),
                "dram_on_w":    avg_rapl_cat(on_runs,  "dram"),
                "uncore_off_w": avg_rapl_cat(off_runs, "uncore"),
                "uncore_on_w":  avg_rapl_cat(on_runs,  "uncore"),
            },
            "gpu": {
                "power_off_w":    avg_gpu(off_runs, "power_w"),
                "power_on_w":     avg_gpu(on_runs,  "power_w"),
                "sm_off_mhz":     avg_gpu(off_runs, "sm_clock_mhz"),
                "sm_on_mhz":      avg_gpu(on_runs,  "sm_clock_mhz"),
                "temp_off_c":     avg_gpu(off_runs, "temp_c"),
                "temp_on_c":      avg_gpu(on_runs,  "temp_c"),
                "temp_mem_off_c": avg_gpu(off_runs, "temp_mem_c"),
                "temp_mem_on_c":  avg_gpu(on_runs,  "temp_mem_c"),
                "util_off_pct":   avg_gpu(off_runs, "util_pct"),
                "util_on_pct":    avg_gpu(on_runs,  "util_pct"),
                "mem_off_mhz":    avg_gpu(off_runs, "mem_clock_mhz"),
                "mem_on_mhz":     avg_gpu(on_runs,  "mem_clock_mhz"),
            },
            "cstate": {
                "C6_off_pct":  avg_cstate(off_runs, "C6"),
                "C6_on_pct":   avg_cstate(on_runs,  "C6"),
                "C1E_off_pct": avg_cstate(off_runs, "C1E"),
                "C1E_on_pct":  avg_cstate(on_runs,  "C1E"),
            },
            "tma": {
                "ipc_off":             avg_perf(off_runs, "ipc"),
                "ipc_on":              avg_perf(on_runs,  "ipc"),
                "frontend_off_pct":    avg_perf(off_runs, "tma_frontend_bound_pct"),
                "frontend_on_pct":     avg_perf(on_runs,  "tma_frontend_bound_pct"),
                "backend_off_pct":     avg_perf(off_runs, "tma_backend_bound_pct"),
                "backend_on_pct":      avg_perf(on_runs,  "tma_backend_bound_pct"),
                "retiring_off_pct":    avg_perf(off_runs, "tma_retiring_pct"),
                "retiring_on_pct":     avg_perf(on_runs,  "tma_retiring_pct"),
                "mem_stall_off_pct":   avg_perf(off_runs, "mem_stall_pct"),
                "mem_stall_on_pct":    avg_perf(on_runs,  "mem_stall_pct"),
                "llc_miss_off":        avg_perf(off_runs, "longest_lat_cache.miss"),
                "llc_miss_on":         avg_perf(on_runs,  "longest_lat_cache.miss"),
            },
            "miss_rate": {
                "qualifying_off_pct":   avg_miss(off_runs, "qualifying_pct"),
                "missed_off_pct":       avg_miss(off_runs, "miss_rate_pct"),
                "c1e_avg_us":           avg_miss(off_runs, "c1e_avg_us"),
                "c1e_max_us":           avg_miss(off_runs, "c1e_max_us"),
                "c6_false_entry_pct":   avg_miss(on_runs,  "c6_false_entry_pct"),
                "c6_avg_us":            avg_miss(on_runs,  "c6_avg_us"),
            },
        }

    return results


def fmt(v, d=1):
    if v is None: return "N/A"
    return f"{v:.{d}f}"

def print_report(results):
    print("\n" + "="*72)
    print("  C-STATE EXPERIMENT RESULTS — 3workloads_20260420_015125")
    print("  Hardware: 2× Xeon E5-2667 v4  |  4× Tesla V100-SXM2-16GB")
    print("="*72)

    for wl, r in sorted(results.items()):
        rt = r["runtime"]
        direction = "faster" if rt["delta_pct"] >= 0 else "slower"
        sig = "***" if rt["p_value"] < 0.01 else ("*" if rt["p_value"] < 0.05 else "ns")

        print(f"\n{'-'*72}")
        print(f"  {wl}  (n={r['n_trials']} trials per condition)")
        print(f"{'-'*72}")

        print(f"\n  RUNTIME")
        print(f"    C6 off : {fmt(rt['off_mean'],1)}s ± {fmt(rt['off_sd'],1)}s   trials={[round(x,1) for x in rt['off_trials']]}")
        print(f"    C6 on  : {fmt(rt['on_mean'],1)}s ± {fmt(rt['on_sd'],1)}s   trials={[round(x,1) for x in rt['on_trials']]}")
        print(f"    Delta  : {rt['delta_pct']:+.1f}% ({direction})   p={rt['p_value']:.3f}{sig}   d={fmt(rt['cohens_d'],1)}")

        gpu = r["gpu"]
        print(f"\n  GPU  (4× V100, mean across GPUs × 4)")
        if gpu['power_off_w']:
            dp = (gpu['power_on_w'] or 0) - (gpu['power_off_w'] or 0)
            print(f"    Power   : off={fmt(gpu['power_off_w'])}W   on={fmt(gpu['power_on_w'])}W   D={dp:+.1f}W")
        else:
            print("    Power: N/A")
        if gpu['sm_off_mhz']:
            dc = (gpu['sm_on_mhz'] or 0) - (gpu['sm_off_mhz'] or 0)
            print(f"    SM Clk  : off={fmt(gpu['sm_off_mhz'],0)}MHz   on={fmt(gpu['sm_on_mhz'],0)}MHz   D={dc:+.0f}MHz")
        else:
            print("    SM Clk: N/A")
        if gpu['temp_off_c']:
            dt = (gpu['temp_on_c'] or 0) - (gpu['temp_off_c'] or 0)
            print(f"    Temp GPU: off={fmt(gpu['temp_off_c'],1)}C   on={fmt(gpu['temp_on_c'],1)}C   D={dt:+.1f}C")
        else:
            print("    Temp: N/A")
        print(f"    Util    : off={fmt(gpu['util_off_pct'],1)}%   on={fmt(gpu['util_on_pct'],1)}%")

        rapl = r["rapl"]
        pkg_delta = ((rapl['pkg_on_w'] or 0) - (rapl['pkg_off_w'] or 0)) if rapl['pkg_off_w'] else None
        print(f"\n  CPU POWER (RAPL)")
        if pkg_delta is not None:
            pct = pkg_delta / (rapl['pkg_off_w'] or 1) * 100
            print(f"    Package : off={fmt(rapl['pkg_off_w'])}W   on={fmt(rapl['pkg_on_w'])}W   D={pkg_delta:+.1f}W  ({pct:+.1f}%)")
        else:
            print("    Package: N/A")
        print(f"    DRAM    : off={fmt(rapl['dram_off_w'])}W   on={fmt(rapl['dram_on_w'])}W" if rapl['dram_off_w'] else "    DRAM: N/A")
        print(f"    Uncore  : off={fmt(rapl['uncore_off_w'])}W   on={fmt(rapl['uncore_on_w'])}W" if rapl['uncore_off_w'] else "    Uncore: N/A")

        cs = r["cstate"]
        print(f"\n  C-STATE RESIDENCY")
        print(f"    C1E : off={fmt(cs['C1E_off_pct'])}%   on={fmt(cs['C1E_on_pct'])}%")
        print(f"    C6  : off={fmt(cs['C6_off_pct'])}%   on={fmt(cs['C6_on_pct'])}%")

        mr = r["miss_rate"]
        print(f"\n  C6 MISS RATE (ftrace)")
        print(f"    C6-off: {fmt(mr['qualifying_off_pct'])}% of idle events lasted >={C6_THRESHOLD_US}us (missed C6 opportunities)")
        if mr['c1e_avg_us']:
            print(f"           C1E avg idle = {fmt(mr['c1e_avg_us'],0)}µs   max = {fmt(mr['c1e_max_us'],0)}µs")
        if mr['c6_false_entry_pct'] is not None:
            print(f"    C6-on : {fmt(mr['c6_false_entry_pct'])}% of C6 entries were too short (<{C6_THRESHOLD_US}us) -- wakeup penalty paid unnecessarily")
        if mr['c6_avg_us']:
            print(f"           C6 avg idle  = {fmt(mr['c6_avg_us'],0)}µs")

        tma = r["tma"]
        if tma["ipc_off"] is not None:
            print(f"\n  PERF TOP-DOWN (TMA Level 1, system-wide 1s intervals)")
            print(f"    IPC          : off={fmt(tma['ipc_off'],2)}   on={fmt(tma['ipc_on'],2)}")
            print(f"    Retiring     : off={fmt(tma['retiring_off_pct'],1)}%   on={fmt(tma['retiring_on_pct'],1)}%   (higher = more useful work)")
            print(f"    Frontend Bnd : off={fmt(tma['frontend_off_pct'],1)}%   on={fmt(tma['frontend_on_pct'],1)}%")
            print(f"    Backend Bnd  : off={fmt(tma['backend_off_pct'],1)}%   on={fmt(tma['backend_on_pct'],1)}%")
            print(f"    Mem Stalls   : off={fmt(tma['mem_stall_off_pct'],1)}%   on={fmt(tma['mem_stall_on_pct'],1)}%   (cold cache after C6 wakeup?)")
            if tma["llc_miss_off"]:
                print(f"    LLC Misses/s : off={tma['llc_miss_off']:.0f}   on={tma['llc_miss_on']:.0f}")
        else:
            print(f"\n  PERF TOP-DOWN: N/A (perf_topdown.txt empty or not parsed)")

    print("\n" + "="*72)
    print("  SUMMARY")
    print("="*72)
    for wl, r in sorted(results.items()):
        rt = r["runtime"]
        sig = "p<0.05" if rt["p_value"] < 0.05 else f"p={rt['p_value']:.2f}"
        arrow = "FASTER" if rt["delta_pct"] > 0.5 else ("SLOWER" if rt["delta_pct"] < -0.5 else "~same")
        print(f"  {wl:6s}: {rt['delta_pct']:+.1f}%  [{arrow}]  {sig}  d={rt['cohens_d']:.1f}  CPU:{fmt(r['rapl']['pkg_off_w'])}→{fmt(r['rapl']['pkg_on_w'])}W")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default="3workloads_20260420_015125",
                        help="Experiment directory name or full path")
    parser.add_argument("--json_out", default="analysis_results.json")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = Path(__file__).parent / exp_dir
    if not exp_dir.exists():
        print(f"ERROR: {exp_dir} does not exist"); sys.exit(1)

    print(f"Analyzing {exp_dir} ...")
    results = analyze_experiment(exp_dir)

    out = Path(__file__).parent / args.json_out
    out.write_text(json.dumps(results, indent=2))
    print(f"JSON saved to {out}")

    print_report(results)
