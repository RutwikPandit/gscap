#!/usr/bin/env python3
"""
Summarize experiment results:
- Per-run idle event distribution (C-state breakdown)
- Mean RAPL power per run
- Mean GPU power/util per run
- vLLM latency percentiles per run
"""
import csv, json, os, statistics

RESULTS = "/users/sorendu/pradyut/experiments/results"

RUNS = [
    ("e_vllm_highrate",  "c6off"),
    ("e_vllm_highrate",  "c6on"),
    ("e_vllm_burstgpt",  "c6off"),
    ("e_vllm_burstgpt",  "c6on"),
    ("e_dlrm_batch1",    "c6off"),
    ("e_dlrm_batch1",    "c6on"),
]

def mean(vals):
    return round(statistics.mean(vals), 3) if vals else None

def pct(vals, p):
    if not vals: return None
    s = sorted(vals)
    return round(s[int(len(s)*p/100)], 3)

# ---- idle_events.csv ----
def parse_idle_events(path):
    """Count entries per state and collect duration distributions."""
    counts = {}
    durations = {}
    total = 0
    try:
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row.get("state_name","?")
                dur  = float(row.get("duration_us", 0))
                counts[name]    = counts.get(name, 0) + 1
                durations.setdefault(name, []).append(dur)
                total += 1
    except Exception as e:
        return {"error": str(e)}, {}
    return counts, durations

# ---- rapl_trace.csv ----
def parse_rapl(path):
    pkg0_vals, pkg1_vals, dram_vals = [], [], []
    try:
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    if "package-0" in k and "dram" not in k:
                        try: pkg0_vals.append(float(v))
                        except: pass
                    elif "package-1" in k and "dram" not in k:
                        try: pkg1_vals.append(float(v))
                        except: pass
                    elif "dram" in k:
                        try: dram_vals.append(float(v))
                        except: pass
    except Exception:
        pass
    return {
        "pkg0_mean_W": mean(pkg0_vals),
        "pkg1_mean_W": mean(pkg1_vals),
        "dram_mean_W": mean(dram_vals),
        "total_cpu_mean_W": round((mean(pkg0_vals) or 0) + (mean(pkg1_vals) or 0), 3),
    }

# ---- gpu_trace.csv ----
def parse_gpu(path):
    power_vals, util_vals, clock_vals = [], [], []
    try:
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                try: power_vals.append(float(row.get("gpu0_power_W","").strip()))
                except: pass
                try: util_vals.append(float(row.get("gpu0_util_pct","").strip()))
                except: pass
                try: clock_vals.append(float(row.get("gpu0_sm_clock_MHz","").strip()))
                except: pass
    except Exception:
        pass
    return {
        "gpu_power_mean_W": mean(power_vals),
        "gpu_util_mean_pct": mean(util_vals),
        "gpu_sm_clock_mean_MHz": mean(clock_vals),
    }

# ---- vllm .jsonl ----
def parse_vllm_jsonl(path):
    latencies = []
    successes = 0
    total = 0
    try:
        with open(path) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    total += 1
                    if d.get("success"):
                        successes += 1
                        ct = d.get("completion_time")
                        if ct: latencies.append(ct * 1000)  # to ms
                except: pass
    except Exception:
        pass
    return {
        "total_requests": total,
        "successful": successes,
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": pct(latencies, 50),
        "latency_p90_ms": pct(latencies, 90),
        "latency_p99_ms": pct(latencies, 99),
    }

all_results = {}

for exp, c6 in RUNS:
    key = f"{exp}/{c6}"
    d = os.path.join(RESULTS, exp, c6)

    idle_counts, idle_durs = parse_idle_events(os.path.join(d, "idle_events.csv"))
    rapl = parse_rapl(os.path.join(d, "rapl_trace.csv"))
    gpu  = parse_gpu(os.path.join(d,  "gpu_trace.csv"))

    # DLRM summary
    dlrm_path = os.path.join(d, "dlrm_output", "dlrm_summary.json")
    dlrm = None
    if os.path.exists(dlrm_path):
        with open(dlrm_path) as f:
            dlrm = json.load(f)

    # run metadata
    meta_path = os.path.join(d, "run_metadata.json")
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)

    # vLLM latencies
    vllm = None
    for fn in os.listdir(d):
        if fn.endswith(".jsonl"):
            vllm = parse_vllm_jsonl(os.path.join(d, fn))
            break

    # idle summary
    total_events = sum(idle_counts.values())
    idle_summary = {}
    for state_name, cnt in sorted(idle_counts.items()):
        durs = idle_durs.get(state_name, [])
        idle_summary[state_name] = {
            "count": cnt,
            "pct": round(cnt/total_events*100, 2) if total_events else 0,
            "mean_dur_us": mean(durs),
            "p50_dur_us": pct(durs, 50),
            "p99_dur_us": pct(durs, 99),
        }

    all_results[key] = {
        "meta": meta,
        "idle_total_events": total_events,
        "idle_by_state": idle_summary,
        "rapl": rapl,
        "gpu": gpu,
        "dlrm": dlrm,
        "vllm": vllm,
    }

print(json.dumps(all_results, indent=2))
