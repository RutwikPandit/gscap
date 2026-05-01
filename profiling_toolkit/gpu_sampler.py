#!/usr/bin/env python3
"""
gpu_sampler.py - GPU telemetry sampler for ML training profiling.

Prefers NVML for lower-overhead polling and falls back to `nvidia-smi` when
Python NVML bindings are unavailable. The CSV schema is kept stable so older
analysis scripts continue to work.
"""

import argparse
import csv
import json
import signal
import subprocess
import sys
import time


GPU_QUERY_FIELDS = [
    "index",
    "name",
    "power.draw",
    "utilization.gpu",
    "utilization.memory",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "pstate",
]


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class NvidiaSmiBackend:
    name = "nvidia-smi"

    def _run_query(self, fields):
        cmd = [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "nvidia-smi query failed")
        return result.stdout

    def discover_gpus(self):
        output = self._run_query(["index", "name"])
        reader = csv.reader(output.splitlines())
        gpus = []
        for row in reader:
            if len(row) < 2:
                continue
            try:
                index = int(row[0].strip())
            except ValueError:
                continue
            gpus.append({"index": index, "name": row[1].strip()})
        return sorted(gpus, key=lambda item: item["index"])

    def read_metrics(self):
        snapshot = {}
        output = self._run_query(GPU_QUERY_FIELDS)
        reader = csv.reader(output.splitlines())
        for row in reader:
            if len(row) < len(GPU_QUERY_FIELDS):
                continue
            try:
                gpu_index = int(row[0].strip())
            except ValueError:
                continue
            snapshot[gpu_index] = {
                "name": row[1].strip(),
                "power_w": safe_float(row[2].strip()),
                "util_pct": safe_float(row[3].strip()),
                "mem_util_pct": safe_float(row[4].strip()),
                "sm_clock_mhz": safe_float(row[5].strip()),
                "mem_clock_mhz": safe_float(row[6].strip()),
                "temp_c": safe_float(row[7].strip()),
                "pstate": row[8].strip(),
            }
        return snapshot


class NvmlBackend:
    name = "nvml"

    def __init__(self):
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError("pynvml not available") from exc

        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handles = []
        self.gpus = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            self.handles.append(handle)
            self.gpus.append({"index": index, "name": str(name)})

    def discover_gpus(self):
        return list(self.gpus)

    def read_metrics(self):
        snapshot = {}
        for gpu in self.gpus:
            handle = self.handles[gpu["index"]]
            pynvml = self.pynvml
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            power_w = None
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            except pynvml.NVMLError:
                power_w = None

            snapshot[gpu["index"]] = {
                "name": gpu["name"],
                "power_w": power_w,
                "util_pct": safe_float(util.gpu),
                "mem_util_pct": safe_float(util.memory),
                "sm_clock_mhz": safe_float(
                    pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
                ),
                "mem_clock_mhz": safe_float(
                    pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
                ),
                "temp_c": safe_float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                ),
                "pstate": f"P{pynvml.nvmlDeviceGetPerformanceState(handle)}",
            }
        return snapshot


def select_backend(mode):
    errors = []
    if mode in {"auto", "nvml"}:
        try:
            return NvmlBackend()
        except Exception as exc:
            errors.append(f"nvml: {exc}")
            if mode == "nvml":
                raise
    if mode in {"auto", "nvidia-smi"}:
        try:
            return NvidiaSmiBackend()
        except Exception as exc:
            errors.append(f"nvidia-smi: {exc}")
            if mode == "nvidia-smi":
                raise
    raise RuntimeError("; ".join(errors) if errors else "No GPU backend available")


class GPUSampler:
    def __init__(self, interval_ms=100.0, output_path="gpu_trace.csv", backend="auto", metadata_output=None):
        self.interval_s = interval_ms / 1000.0
        self.output_path = output_path
        self.metadata_output = metadata_output
        self.backend = select_backend(backend)
        self.gpus = self.backend.discover_gpus()
        self.running = False

        if not self.gpus:
            print("ERROR: No NVIDIA GPUs discovered.")
            sys.exit(1)

        gpu_desc = ", ".join(f"gpu{gpu['index']}={gpu['name']}" for gpu in self.gpus)
        print(f"Discovered GPUs: {gpu_desc}")
        print(f"Using backend: {self.backend.name}")
        print(f"Sampling interval: {interval_ms}ms")

        if self.metadata_output:
            with open(self.metadata_output, "w") as f:
                json.dump(
                    {
                        "backend": self.backend.name,
                        "gpus": self.gpus,
                        "interval_ms": interval_ms,
                    },
                    f,
                    indent=2,
                )

    def run(self, duration=None):
        self.running = True

        def handle_signal(sig, frame):
            del sig, frame
            self.running = False

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

        header = ["timestamp_s", "elapsed_s"]
        for gpu in self.gpus:
            prefix = f"gpu{gpu['index']}"
            header.extend(
                [
                    f"{prefix}_power_W",
                    f"{prefix}_util_pct",
                    f"{prefix}_mem_util_pct",
                    f"{prefix}_sm_clock_MHz",
                    f"{prefix}_mem_clock_MHz",
                    f"{prefix}_temp_C",
                    f"{prefix}_pstate",
                ]
            )

        start_time = time.time()
        prev_time = start_time
        sample_count = 0

        with open(self.output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)

            while self.running:
                target = prev_time + self.interval_s
                now = time.time()
                if target > now:
                    time.sleep(target - now)

                curr_time = time.time()
                try:
                    snapshot = self.backend.read_metrics()
                except Exception:
                    snapshot = {}

                row = [f"{curr_time:.6f}", f"{curr_time - start_time:.6f}"]
                for gpu in self.gpus:
                    metrics = snapshot.get(gpu["index"], {})
                    row.extend(
                        [
                            "" if metrics.get("power_w") is None else f"{metrics['power_w']:.3f}",
                            "" if metrics.get("util_pct") is None else f"{metrics['util_pct']:.3f}",
                            "" if metrics.get("mem_util_pct") is None else f"{metrics['mem_util_pct']:.3f}",
                            "" if metrics.get("sm_clock_mhz") is None else f"{metrics['sm_clock_mhz']:.3f}",
                            "" if metrics.get("mem_clock_mhz") is None else f"{metrics['mem_clock_mhz']:.3f}",
                            "" if metrics.get("temp_c") is None else f"{metrics['temp_c']:.3f}",
                            metrics.get("pstate", ""),
                        ]
                    )

                writer.writerow(row)
                sample_count += 1
                if sample_count % 200 == 0:
                    f.flush()
                prev_time = curr_time

                if duration and (curr_time - start_time) >= duration:
                    break

        elapsed = time.time() - start_time
        print(f"Done: {sample_count} GPU samples in {elapsed:.1f}s -> {self.output_path}")


def main():
    parser = argparse.ArgumentParser(description="GPU telemetry sampler for ML profiling")
    parser.add_argument("--interval_ms", type=float, default=100.0, help="Sampling interval in milliseconds")
    parser.add_argument("--output", type=str, default="gpu_trace.csv", help="Output CSV path")
    parser.add_argument("--duration", type=float, default=None, help="Duration in seconds")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "nvml", "nvidia-smi"],
        help="Telemetry backend preference",
    )
    parser.add_argument(
        "--metadata_output",
        type=str,
        default=None,
        help="Optional JSON file to record backend and GPU discovery details",
    )
    args = parser.parse_args()

    sampler = GPUSampler(
        interval_ms=args.interval_ms,
        output_path=args.output,
        backend=args.backend,
        metadata_output=args.metadata_output,
    )
    sampler.run(duration=args.duration)


if __name__ == "__main__":
    main()
