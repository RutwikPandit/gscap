#!/usr/bin/env python3
"""
analyze_rl_vllm.py  —  Analysis of RL (GRPO) and vLLM C-state experiments.

RL experiment:  rl_2x2_20260420_031555/
    Conditions: {default, pinned} x {c6off, c6on}  (3 trials each)
    Dir names:  R00_default_c6off_trial1 ...

vLLM experiment: vllm_cstate_20260420_033441/
    Conditions: c6off, c6on  (3 trials each)
    Dir names:  VLLM_c6off_trial1 ...
"""

import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).parent
RL_DIR   = BASE / "rl_2x2_20260420_031555"
VLLM_DIR = BASE / "vllm_cstate_20260420_033441"

# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
def mean(v):  return sum(v) / len(v) if v else 0.0
def var(v):
    if len(v) < 2: return 0.0
    m = mean(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)
def sd(v):    return math.sqrt(var(v))

def welch_t(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2: return 0.0
    va, vb = var(a) / na, var(b) / nb
    d = math.sqrt(va + vb)
    return (mean(a) - mean(b)) / d if d else 0.0

def welch_df(a, b):
    na, nb = len(a), len(b)
    if na < 2 or nb < 2: return 1.0
    va, vb = var(a) / na, var(b) / nb
    num = (va + vb) ** 2
    den = va ** 2 / (na - 1) + vb ** 2 / (nb - 1)
    return num / den if den else 1.0

def p_approx(t, df):
    abst = abs(t)
    adj  = abst * math.sqrt(df / (df + abst * abst))
    z    = adj / math.sqrt(2)
    p1   = 0.5 * math.erfc(z)
    return 2 * p1

def cohens_d(a, b):
    pooled = math.sqrt((var(a) + var(b)) / 2) if (var(a) + var(b)) > 0 else 1.0
    return abs(mean(a) - mean(b)) / pooled

def fmt(v, d=1):
    return "N/A" if v is None else f"{v:.{d}f}"

# ---------------------------------------------------------------------------
# Shared parsers
# ---------------------------------------------------------------------------

def parse_gpu(run_dir: Path):
    p = run_dir / "gpu_trace.csv"
    if not p.exists(): return {}
    cols, rows = {}, []
    try:
        with open(p) as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i == 0:
                    cols = {c.strip(): j for j, c in enumerate(row)}
                else:
                    rows.append([c.strip() for c in row])
    except: return {}

    def col_mean(name):
        idx = cols.get(name)
        if idx is None: return None
        vals = []
        for r in rows:
            if idx >= len(r): continue
            raw = r[idx].strip()
            num = raw.split()[0] if raw else raw
            try: vals.append(float(num))
            except: pass
        return mean(vals) if vals else None

    return {
        "util_pct":     col_mean("utilization.gpu [%]"),
        "power_w":      col_mean("power.draw [W]"),
        "sm_clock_mhz": col_mean("clocks.current.sm [MHz]"),
        "mem_used_mib": col_mean("memory.used [MiB]"),
        "temp_c":       col_mean("temperature.gpu"),
    }


def parse_rapl_3col(run_dir: Path):
    """3-column RAPL: ts domain energy_uj  (RL and vLLM format)."""
    p = run_dir / "rapl_trace.txt"
    if not p.exists(): return {}
    series = defaultdict(list)
    try:
        with open(p) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3: continue
                ts, domain, e_str = parts[0], parts[1], parts[2]
                try:
                    series[domain].append((int(ts), int(e_str)))
                except: pass
    except: return {}

    # Compute mean power W from energy deltas per domain
    domain_power = {}
    for domain, readings in series.items():
        if len(readings) < 2: continue
        watts = []
        for i in range(1, len(readings)):
            ts1, e1 = readings[i - 1]
            ts2, e2 = readings[i]
            dt = (ts2 - ts1) / 1000.0   # ms -> s
            de = e2 - e1
            if dt > 0.05 and 0 <= de < 1e12:
                watts.append(de / 1e6 / dt)
        if watts:
            domain_power[domain] = mean(watts)

    # Aggregate: domain "0", "1" = package; "0:0", "0:1" = sub-domains
    cats = defaultdict(float)
    for domain, w in domain_power.items():
        depth = domain.count(":")
        if depth == 0:
            cats["package"] += w
        elif depth == 1:
            # Sub-domain index — we don't have the name, so just lump
            cats["subdomain"] += w
    return dict(cats)


# ---------------------------------------------------------------------------
# RL-specific parsers
# ---------------------------------------------------------------------------

def parse_rl_cstate_delta(run_dir: Path):
    """Parse cstate_delta.json which has state_pct already computed."""
    p = run_dir / "cstate_delta.json"
    if not p.exists(): return {}
    try:
        d = json.loads(p.read_text())
        return d.get("state_pct", {})
    except: return {}


def load_rl_experiment(rl_dir: Path):
    """
    Returns dict: condition_label -> list of per-trial dicts.
    condition_label: 'default_c6off', 'default_c6on', 'pinned_c6off', 'pinned_c6on'
    """
    data = defaultdict(list)
    for d in sorted(rl_dir.iterdir()):
        if not d.is_dir(): continue
        # Name: R00_default_c6off_trial1
        m = re.match(r"R\d+_(\w+)_(c6\w+)_trial(\d+)", d.name)
        if not m: continue
        affinity, cstate_cond, trial = m.group(1), m.group(2), m.group(3)
        cond = f"{affinity}_{cstate_cond}"

        summary = json.loads((d / "run_summary.json").read_text()) if (d / "run_summary.json").exists() else {}
        gpu     = parse_gpu(d)
        rapl    = parse_rapl_3col(d)
        cstate  = parse_rl_cstate_delta(d)

        data[cond].append({
            "elapsed_s":    summary.get("elapsed_s"),
            "steps_per_s":  summary.get("steps_per_s"),
            "gpu":          gpu,
            "rapl":         rapl,
            "cstate":       cstate,
        })
    return dict(data)


# ---------------------------------------------------------------------------
# vLLM-specific parsers
# ---------------------------------------------------------------------------

def parse_vllm_latency(run_dir: Path):
    """Parse vllm_results.jsonl for per-request latency."""
    p = run_dir / "vllm_results.jsonl"
    if not p.exists(): return {}
    lats = []
    ttft = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line: continue
                rec = json.loads(line)
                if not rec.get("success"): continue
                # completion_time = processing latency (time from send to final response)
                # NOT an absolute timestamp — using it directly gives correct per-request latency
                lat = rec["completion_time"]
                lats.append(lat)
                if "first_token_time" in rec and rec["first_token_time"]:
                    ttft.append(rec["first_token_time"])
    except: return {}
    if not lats: return {}

    lats.sort()
    return {
        "n_requests":  len(lats),
        "mean_lat_s":  mean(lats),
        "p50_lat_s":   lats[len(lats) // 2],
        "p90_lat_s":   lats[int(len(lats) * 0.90)],
        "p99_lat_s":   lats[int(len(lats) * 0.99)],
        "ttft_mean_s": mean(ttft) if ttft else None,
    }


def parse_vllm_cstate(run_dir: Path):
    """Compute C-state residency % from pre/post JSON snapshots."""
    pre_p  = run_dir / "cstate_pre.json"
    post_p = run_dir / "cstate_post.json"
    if not pre_p.exists() or not post_p.exists(): return {}
    try:
        pre  = json.loads(pre_p.read_text())
        post = json.loads(post_p.read_text())
    except: return {}

    total_time, state_time = 0, defaultdict(int)
    for cpu in pre.get("cpus", {}):
        if cpu not in post.get("cpus", {}): continue
        for state, pvals in pre["cpus"][cpu].items():
            if state not in post["cpus"][cpu]: continue
            delta_t = post["cpus"][cpu][state]["time_us"] - pvals["time_us"]
            if delta_t < 0: continue
            state_time[state] += delta_t
            total_time        += delta_t

    if total_time == 0: return {}
    return {s: t / total_time * 100 for s, t in state_time.items()}


def load_vllm_experiment(vllm_dir: Path):
    """Returns dict: cstate_cond -> list of per-trial dicts."""
    data = defaultdict(list)
    for d in sorted(vllm_dir.iterdir()):
        if not d.is_dir(): continue
        # Name: VLLM_c6off_trial1
        m = re.match(r"VLLM_(c6\w+)_trial(\d+)", d.name)
        if not m: continue
        cond = m.group(1)

        summary = json.loads((d / "run_summary.json").read_text()) if (d / "run_summary.json").exists() else {}
        lat    = parse_vllm_latency(d)
        gpu    = parse_gpu(d)
        rapl   = parse_rapl_3col(d)
        cstate = parse_vllm_cstate(d)

        data[cond].append({
            "elapsed_s": summary.get("elapsed_s"),
            "lat":       lat,
            "gpu":       gpu,
            "rapl":      rapl,
            "cstate":    cstate,
        })
    return dict(data)


# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------

def sig_stars(p):
    if p < 0.01: return "***"
    if p < 0.05: return "*"
    return "ns"

def avg(runs, key_path):
    """key_path: 'gpu.power_w' etc."""
    keys = key_path.split(".")
    vals = []
    for r in runs:
        v = r
        for k in keys:
            v = v.get(k) if isinstance(v, dict) else None
            if v is None: break
        if v is not None:
            try: vals.append(float(v))
            except: pass
    return mean(vals) if vals else None


# ---------------------------------------------------------------------------
# RL report
# ---------------------------------------------------------------------------

def report_rl(data):
    print("\n" + "=" * 72)
    print("  RL (GRPO/TinyLlama)  —  rl_2x2_20260420_031555")
    print("  Conditions: {default, pinned} x {c6off, c6on}  (3 trials each)")
    print("  Metric: elapsed_s for 15 GRPO steps, batch=4, 4×V100")
    print("=" * 72)

    # Compare c6off vs c6on collapsed across affinities
    for affinity in ("default", "pinned"):
        off_runs = data.get(f"{affinity}_c6off", [])
        on_runs  = data.get(f"{affinity}_c6on",  [])
        if not off_runs or not on_runs:
            print(f"\n  [{affinity}] — missing data")
            continue

        off_t = [r["elapsed_s"] for r in off_runs if r["elapsed_s"]]
        on_t  = [r["elapsed_s"] for r in on_runs  if r["elapsed_s"]]

        t_stat = welch_t(off_t, on_t)
        df     = welch_df(off_t, on_t)
        p_val  = p_approx(t_stat, df)
        cd     = cohens_d(off_t, on_t)
        delta_pct = (mean(off_t) - mean(on_t)) / mean(off_t) * 100 if off_t else 0

        print(f"\n  [{affinity.upper()}]")
        print(f"  {'─'*68}")
        print(f"  RUNTIME (15 steps)")
        print(f"    C6 off : {fmt(mean(off_t))}s ± {fmt(sd(off_t))}s   trials={[round(x,1) for x in off_t]}")
        print(f"    C6 on  : {fmt(mean(on_t))}s ± {fmt(sd(on_t))}s   trials={[round(x,1) for x in on_t]}")
        direction = "faster" if delta_pct >= 0 else "slower"
        print(f"    Delta  : {delta_pct:+.1f}% ({direction})   p={p_val:.3f}{sig_stars(p_val)}   d={cd:.2f}")

        # GPU
        off_gpu_w  = avg(off_runs, "gpu.power_w")
        on_gpu_w   = avg(on_runs,  "gpu.power_w")
        off_sm     = avg(off_runs, "gpu.sm_clock_mhz")
        on_sm      = avg(on_runs,  "gpu.sm_clock_mhz")
        off_util   = avg(off_runs, "gpu.util_pct")
        on_util    = avg(on_runs,  "gpu.util_pct")
        print(f"\n  GPU (4× V100, all GPUs averaged)")
        print(f"    Power : off={fmt(off_gpu_w)}W   on={fmt(on_gpu_w)}W   D={((on_gpu_w or 0)-(off_gpu_w or 0)):+.1f}W" if off_gpu_w else "    Power : N/A")
        print(f"    SM Clk: off={fmt(off_sm,0)}MHz   on={fmt(on_sm,0)}MHz   D={((on_sm or 0)-(off_sm or 0)):+.0f}MHz" if off_sm else "    SM Clk: N/A")
        print(f"    Util  : off={fmt(off_util,1)}%   on={fmt(on_util,1)}%")

        # RAPL
        off_pkg = avg(off_runs, "rapl.package")
        on_pkg  = avg(on_runs,  "rapl.package")
        print(f"\n  CPU POWER (RAPL)")
        if off_pkg:
            dpkg = (on_pkg or 0) - (off_pkg or 0)
            print(f"    Package: off={fmt(off_pkg)}W   on={fmt(on_pkg)}W   D={dpkg:+.1f}W  ({dpkg/(off_pkg or 1)*100:+.1f}%)")
        else:
            print(f"    Package: N/A")

        # C-state
        off_c6  = avg(off_runs, "cstate.C6")
        on_c6   = avg(on_runs,  "cstate.C6")
        off_c1e = avg(off_runs, "cstate.C1E")
        on_c1e  = avg(on_runs,  "cstate.C1E")
        print(f"\n  C-STATE RESIDENCY")
        print(f"    C1E: off={fmt(off_c1e)}%   on={fmt(on_c1e)}%")
        print(f"    C6 : off={fmt(off_c6)}%   on={fmt(on_c6)}%")


# ---------------------------------------------------------------------------
# vLLM report
# ---------------------------------------------------------------------------

def report_vllm(data):
    print("\n" + "=" * 72)
    print("  vLLM (TinyLlama-1.1B)  —  vllm_cstate_20260420_033441")
    print("  Conditions: c6off, c6on  (3 trials each)")
    print("  Metric: per-request latency for 275 concurrent requests, 90s window")
    print("=" * 72)

    off_runs = data.get("c6off", [])
    on_runs  = data.get("c6on",  [])

    # Mean latency comparison
    off_lat  = [r["lat"]["mean_lat_s"] for r in off_runs if r["lat"].get("mean_lat_s")]
    on_lat   = [r["lat"]["mean_lat_s"] for r in on_runs  if r["lat"].get("mean_lat_s")]

    off_p90  = [r["lat"]["p90_lat_s"]  for r in off_runs if r["lat"].get("p90_lat_s")]
    on_p90   = [r["lat"]["p90_lat_s"]  for r in on_runs  if r["lat"].get("p90_lat_s")]

    off_ttft = [r["lat"]["ttft_mean_s"] for r in off_runs if r["lat"].get("ttft_mean_s")]
    on_ttft  = [r["lat"]["ttft_mean_s"] for r in on_runs  if r["lat"].get("ttft_mean_s")]

    off_elapsed = [r["elapsed_s"] for r in off_runs if r["elapsed_s"]]
    on_elapsed  = [r["elapsed_s"] for r in on_runs  if r["elapsed_s"]]

    t_stat = welch_t(off_lat, on_lat)
    df     = welch_df(off_lat, on_lat)
    p_val  = p_approx(t_stat, df)
    cd     = cohens_d(off_lat, on_lat)
    delta_pct = (mean(off_lat) - mean(on_lat)) / mean(off_lat) * 100 if off_lat else 0

    print(f"\n  LATENCY (per-request)")
    print(f"    Mean  — C6 off: {fmt(mean(off_lat),3)}s ± {fmt(sd(off_lat),3)}s   trials={[round(x,3) for x in off_lat]}")
    print(f"    Mean  — C6 on : {fmt(mean(on_lat),3)}s ± {fmt(sd(on_lat),3)}s   trials={[round(x,3) for x in on_lat]}")
    direction = "lower latency" if delta_pct >= 0 else "higher latency"
    print(f"    Delta : {delta_pct:+.2f}% ({direction} with C6 on)   p={p_val:.3f}{sig_stars(p_val)}   d={cd:.2f}")
    print(f"\n    P90   — C6 off: {fmt(mean(off_p90),3)}s    C6 on: {fmt(mean(on_p90),3)}s")
    if off_ttft:
        print(f"    TTFT  — C6 off: {fmt(mean(off_ttft),3)}s    C6 on: {fmt(mean(on_ttft),3)}s")
    print(f"\n    Elapsed (window) — C6 off: {fmt(mean(off_elapsed),1)}s    C6 on: {fmt(mean(on_elapsed),1)}s")

    # GPU
    off_gpu_w = avg(off_runs, "gpu.power_w")
    on_gpu_w  = avg(on_runs,  "gpu.power_w")
    off_sm    = avg(off_runs, "gpu.sm_clock_mhz")
    on_sm     = avg(on_runs,  "gpu.sm_clock_mhz")
    off_util  = avg(off_runs, "gpu.util_pct")
    on_util   = avg(on_runs,  "gpu.util_pct")
    print(f"\n  GPU (serving, all 4 V100s)")
    print(f"    Power : off={fmt(off_gpu_w)}W   on={fmt(on_gpu_w)}W   D={((on_gpu_w or 0)-(off_gpu_w or 0)):+.1f}W" if off_gpu_w else "    Power : N/A")
    print(f"    SM Clk: off={fmt(off_sm,0)}MHz   on={fmt(on_sm,0)}MHz" if off_sm else "    SM Clk: N/A")
    print(f"    Util  : off={fmt(off_util,1)}%   on={fmt(on_util,1)}%")

    # RAPL
    off_pkg = avg(off_runs, "rapl.package")
    on_pkg  = avg(on_runs,  "rapl.package")
    print(f"\n  CPU POWER (RAPL)")
    if off_pkg:
        dpkg = (on_pkg or 0) - (off_pkg or 0)
        print(f"    Package: off={fmt(off_pkg)}W   on={fmt(on_pkg)}W   D={dpkg:+.1f}W  ({dpkg/(off_pkg or 1)*100:+.1f}%)")
    else:
        print(f"    Package: N/A")

    # C-state
    off_c6  = avg(off_runs, "cstate.C6")
    on_c6   = avg(on_runs,  "cstate.C6")
    off_c1e = avg(off_runs, "cstate.C1E")
    on_c1e  = avg(on_runs,  "cstate.C1E")
    print(f"\n  C-STATE RESIDENCY (pre/post snapshot delta)")
    print(f"    C1E: off={fmt(off_c1e)}%   on={fmt(on_c1e)}%")
    print(f"    C6 : off={fmt(off_c6)}%   on={fmt(on_c6)}%")


# ---------------------------------------------------------------------------
# Combined summary
# ---------------------------------------------------------------------------

def print_combined_summary(rl_data, vllm_data):
    print("\n" + "=" * 72)
    print("  COMBINED SUMMARY  (C6 enabled vs disabled)")
    print("=" * 72)
    print(f"\n  {'Workload':<22} {'Metric':<22} {'C6 off':>10} {'C6 on':>10} {'Delta':>10} {'Sig':>5}")
    print(f"  {'-'*22} {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*5}")

    # RL (collapse default + pinned)
    for aff in ("default", "pinned"):
        off_r = rl_data.get(f"{aff}_c6off", [])
        on_r  = rl_data.get(f"{aff}_c6on",  [])
        if not off_r or not on_r: continue
        off_t = [r["elapsed_s"] for r in off_r if r["elapsed_s"]]
        on_t  = [r["elapsed_s"] for r in on_r  if r["elapsed_s"]]
        d_pct = (mean(off_t) - mean(on_t)) / mean(off_t) * 100 if off_t else 0
        t_stat = welch_t(off_t, on_t)
        p_val  = p_approx(t_stat, welch_df(off_t, on_t))
        label = f"RL-GRPO ({aff})"
        print(f"  {label:<22} {'runtime (s)':<22} {fmt(mean(off_t)):>10} {fmt(mean(on_t)):>10} {d_pct:>+9.1f}% {sig_stars(p_val):>5}")

    # vLLM
    off_r = vllm_data.get("c6off", [])
    on_r  = vllm_data.get("c6on",  [])
    if off_r and on_r:
        off_l = [r["lat"]["mean_lat_s"] for r in off_r if r["lat"].get("mean_lat_s")]
        on_l  = [r["lat"]["mean_lat_s"] for r in on_r  if r["lat"].get("mean_lat_s")]
        d_pct = (mean(off_l) - mean(on_l)) / mean(off_l) * 100 if off_l else 0
        t_stat = welch_t(off_l, on_l)
        p_val  = p_approx(t_stat, welch_df(off_l, on_l))
        print(f"  {'vLLM (TinyLlama)':<22} {'mean latency (s)':<22} {fmt(mean(off_l),3):>10} {fmt(mean(on_l),3):>10} {d_pct:>+9.2f}% {sig_stars(p_val):>5}")

        # RAPL summary
        off_pkg = avg(off_r, "rapl.package")
        on_pkg  = avg(on_r,  "rapl.package")
        if off_pkg:
            d_pct_rapl = ((on_pkg or 0) - off_pkg) / off_pkg * 100
            print(f"  {'vLLM (TinyLlama)':<22} {'CPU pkg power (W)':<22} {fmt(off_pkg):>10} {fmt(on_pkg):>10} {d_pct_rapl:>+9.1f}%  {'':>5}")

    print()
    print("  Key: *** p<0.01  * p<0.05  ns=not significant")
    print("  Delta: positive = C6 on is faster/lower/better")
    print()


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

def build_json(rl_data, vllm_data):
    out = {"rl": {}, "vllm": {}}

    for cond, runs in rl_data.items():
        out["rl"][cond] = [{
            "elapsed_s":   r["elapsed_s"],
            "gpu_power_w": r["gpu"].get("power_w"),
            "gpu_util_pct":r["gpu"].get("util_pct"),
            "pkg_power_w": r["rapl"].get("package"),
            "c6_pct":      r["cstate"].get("C6"),
            "c1e_pct":     r["cstate"].get("C1E"),
        } for r in runs]

    for cond, runs in vllm_data.items():
        out["vllm"][cond] = [{
            "elapsed_s":   r["elapsed_s"],
            "mean_lat_s":  r["lat"].get("mean_lat_s"),
            "p90_lat_s":   r["lat"].get("p90_lat_s"),
            "ttft_mean_s": r["lat"].get("ttft_mean_s"),
            "n_requests":  r["lat"].get("n_requests"),
            "gpu_power_w": r["gpu"].get("power_w"),
            "pkg_power_w": r["rapl"].get("package"),
            "c6_pct":      r["cstate"].get("C6"),
            "c1e_pct":     r["cstate"].get("C1E"),
        } for r in runs]

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Loading RL data from {RL_DIR} ...")
    rl_data = load_rl_experiment(RL_DIR)
    print(f"  Conditions found: {sorted(rl_data.keys())}")

    print(f"Loading vLLM data from {VLLM_DIR} ...")
    vllm_data = load_vllm_experiment(VLLM_DIR)
    print(f"  Conditions found: {sorted(vllm_data.keys())}")

    report_rl(rl_data)
    report_vllm(vllm_data)
    print_combined_summary(rl_data, vllm_data)

    json_out = BASE / "rl_vllm_analysis.json"
    json_out.write_text(json.dumps(build_json(rl_data, vllm_data), indent=2))
    print(f"JSON saved to {json_out}")
