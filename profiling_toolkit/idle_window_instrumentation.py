#!/usr/bin/env python3
"""
idle_window_instrumentation.py — PyTorch hooks to mark CPU idle/active phases.

Instruments a PyTorch training loop to emit timestamps at phase boundaries:
  data_load_start → data_load_end → preprocess_start → preprocess_end →
  gpu_transfer_start → gpu_transfer_end → gpu_compute_start → gpu_compute_end

The idle window (from the CPU's perspective) is primarily gpu_compute_start
to gpu_compute_end, when the CPU is waiting on torch.cuda.synchronize() or
the next data batch is not yet needed.

This module provides:
1. TrainingPhaseTracer — wraps any training loop with phase annotations
2. CUDAEventTimer     — uses CUDA events for precise GPU-side timing
3. PhaseLogger        — writes phase events to CSV with nanosecond timestamps

Usage:
    from idle_window_instrumentation import TrainingPhaseTracer

    tracer = TrainingPhaseTracer(output_path="phase_trace.csv")

    for epoch in range(num_epochs):
        for batch_idx, (data, target) in enumerate(dataloader):
            tracer.mark("data_load_end")

            # Preprocessing
            tracer.mark("preprocess_start")
            data = transform(data)
            tracer.mark("preprocess_end")

            # GPU transfer
            tracer.mark("gpu_transfer_start")
            data, target = data.cuda(), target.cuda()
            tracer.mark("gpu_transfer_end")

            # Forward + backward
            tracer.mark("gpu_compute_start")
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()  # Wait for GPU
            tracer.mark("gpu_compute_end")

            tracer.end_iteration(epoch, batch_idx, loss.item())

            # Next iteration's data_load starts here
            tracer.mark("data_load_start")

    tracer.finish()
"""

import csv
import os
import time

# Try importing torch — this module can also be used standalone for trace analysis
try:
    import torch
    import torch.cuda
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class PhaseLogger:
    """Writes phase transition events to CSV with high-resolution timestamps."""

    def __init__(self, output_path="phase_trace.csv"):
        self.output_path = output_path
        self.events = []
        self.start_time = time.time_ns()

    def log(self, phase, epoch=None, iteration=None, extra=None):
        """Log a phase transition event."""
        ts_ns = time.time_ns()
        self.events.append({
            "timestamp_ns": ts_ns,
            "elapsed_ns": ts_ns - self.start_time,
            "elapsed_ms": (ts_ns - self.start_time) / 1e6,
            "phase": phase,
            "epoch": epoch,
            "iteration": iteration,
            "extra": extra or ""
        })

    def save(self):
        """Write all events to CSV."""
        with open(self.output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "timestamp_ns", "elapsed_ns", "elapsed_ms",
                "phase", "epoch", "iteration", "extra"
            ])
            writer.writeheader()
            writer.writerows(self.events)
        print(f"Phase trace: {len(self.events)} events → {self.output_path}")


class CUDAEventTimer:
    """Uses CUDA events for precise GPU-side timing.

    CUDA events measure time on the GPU clock, which is more accurate
    than host-side time.time() for GPU operations. The idle window
    from the CPU's perspective includes both the GPU compute time
    AND any synchronization overhead.
    """

    def __init__(self):
        if not HAS_TORCH or not torch.cuda.is_available():
            self.enabled = False
            return
        self.enabled = True
        self.events = {}

    def record(self, name):
        """Record a CUDA event."""
        if not self.enabled:
            return
        if name not in self.events:
            self.events[name] = []
        evt = torch.cuda.Event(enable_timing=True)
        evt.record()
        self.events[name].append(evt)

    def elapsed_ms(self, start_name, end_name, index=-1):
        """Get elapsed time between two CUDA events in milliseconds."""
        if not self.enabled:
            return 0.0
        start_evt = self.events[start_name][index]
        end_evt = self.events[end_name][index]
        end_evt.synchronize()
        return start_evt.elapsed_time(end_evt)


class TrainingPhaseTracer:
    """Wraps a training loop to trace CPU idle/active phases.

    Designed to be minimally invasive — just add mark() calls at
    phase boundaries in your training loop.
    """

    def __init__(self, output_path="phase_trace.csv", log_cuda_events=True):
        self.logger = PhaseLogger(output_path)
        self.cuda_timer = CUDAEventTimer() if log_cuda_events else None
        self.current_epoch = 0
        self.current_iter = 0

        # Idle window tracking
        self.idle_windows = []  # List of (start_ns, end_ns, duration_ms)
        self._idle_start = None

        # Per-phase duration accumulators (for summary stats)
        self.phase_durations = {}
        self._last_mark_time = None
        self._last_mark_phase = None

    def mark(self, phase):
        """Mark a phase transition point.

        Standard phase names:
          data_load_start, data_load_end,
          preprocess_start, preprocess_end,
          gpu_transfer_start, gpu_transfer_end,
          gpu_compute_start, gpu_compute_end
        """
        now_ns = time.time_ns()
        self.logger.log(phase, self.current_epoch, self.current_iter)

        # Track phase durations
        if self._last_mark_time is not None and self._last_mark_phase is not None:
            dur_ms = (now_ns - self._last_mark_time) / 1e6
            key = f"{self._last_mark_phase}→{phase}"
            if key not in self.phase_durations:
                self.phase_durations[key] = []
            self.phase_durations[key].append(dur_ms)

        # Track idle windows (GPU compute phase = CPU idle)
        if phase == "gpu_compute_start":
            self._idle_start = now_ns
        elif phase == "gpu_compute_end" and self._idle_start is not None:
            dur_ms = (now_ns - self._idle_start) / 1e6
            self.idle_windows.append((self._idle_start, now_ns, dur_ms))
            self._idle_start = None

        # CUDA event recording
        if self.cuda_timer and "gpu" in phase:
            self.cuda_timer.record(phase)

        self._last_mark_time = now_ns
        self._last_mark_phase = phase

    def end_iteration(self, epoch, iteration, loss=None):
        """Mark end of a training iteration with metadata."""
        self.current_epoch = epoch
        self.current_iter = iteration
        extra = f"loss={loss:.6f}" if loss is not None else ""
        self.logger.log("iteration_end", epoch, iteration, extra)

    def finish(self):
        """Finalize tracing: save logs and print summary."""
        self.logger.save()
        self._print_summary()
        self._save_idle_windows()

    def _print_summary(self):
        """Print summary statistics of phase durations and idle windows."""
        print("\n" + "=" * 60)
        print("Training Phase Profiling Summary")
        print("=" * 60)

        if self.phase_durations:
            print("\nPhase Durations (ms):")
            print(f"  {'Phase':<40} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} {'Count':>6}")
            print("  " + "-" * 78)
            for phase, durations in sorted(self.phase_durations.items()):
                if len(durations) > 0:
                    import statistics
                    mean = statistics.mean(durations)
                    std = statistics.stdev(durations) if len(durations) > 1 else 0
                    print(f"  {phase:<40} {mean:>8.2f} {std:>8.2f} "
                          f"{min(durations):>8.2f} {max(durations):>8.2f} {len(durations):>6}")

        if self.idle_windows:
            durations = [w[2] for w in self.idle_windows]
            import statistics
            print(f"\nIdle Windows (GPU compute phases):")
            print(f"  Count:  {len(durations)}")
            print(f"  Mean:   {statistics.mean(durations):.2f} ms")
            print(f"  Stdev:  {statistics.stdev(durations):.2f} ms" if len(durations) > 1 else "")
            print(f"  Min:    {min(durations):.2f} ms")
            print(f"  Max:    {max(durations):.2f} ms")
            print(f"  Median: {statistics.median(durations):.2f} ms")

            total_time = (self.idle_windows[-1][1] - self.idle_windows[0][0]) / 1e6
            total_idle = sum(durations)
            print(f"\n  Total trace time:   {total_time:.1f} ms")
            print(f"  Total idle time:    {total_idle:.1f} ms ({total_idle/total_time*100:.1f}%)")
            print(f"  Total active time:  {total_time - total_idle:.1f} ms ({(total_time-total_idle)/total_time*100:.1f}%)")

            # C-state opportunity analysis
            print(f"\n  C-State Opportunity Analysis:")
            c6_eligible = sum(1 for d in durations if d > 0.5)   # >500µs
            c3_eligible = sum(1 for d in durations if 0.05 < d <= 0.5)
            c1_eligible = sum(1 for d in durations if d <= 0.05)
            print(f"    C6 eligible (>500µs):   {c6_eligible} ({c6_eligible/len(durations)*100:.1f}%)")
            print(f"    C3 eligible (50-500µs): {c3_eligible} ({c3_eligible/len(durations)*100:.1f}%)")
            print(f"    C1 only (<50µs):        {c1_eligible} ({c1_eligible/len(durations)*100:.1f}%)")

    def _save_idle_windows(self):
        """Save idle window data for Exp 2 (predictor accuracy)."""
        idle_path = self.logger.output_path.replace(".csv", "_idle_windows.csv")
        with open(idle_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["window_idx", "start_ns", "end_ns", "duration_ms"])
            for idx, (start, end, dur) in enumerate(self.idle_windows):
                writer.writerow([idx, start, end, f"{dur:.4f}"])
        print(f"Idle windows: {len(self.idle_windows)} windows → {idle_path}")


# ============================================================
# Example: Minimal instrumented training loop
# ============================================================

def example_instrumented_training():
    """Example showing how to instrument a ResNet-50 training loop."""
    if not HAS_TORCH:
        print("PyTorch not available — showing example code only")
        return

    import torchvision.models as models
    import torch.nn as nn
    import torch.optim as optim

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # Fake dataset (replace with your actual dataloader)
    batch_size = 32
    dummy_data = torch.randn(batch_size, 3, 224, 224)
    dummy_target = torch.randint(0, 1000, (batch_size,))

    # Initialize tracer
    tracer = TrainingPhaseTracer(output_path="resnet50_phase_trace.csv")

    num_iterations = 100
    tracer.mark("data_load_start")

    for i in range(num_iterations):
        # Simulate data loading (in real code, this is the dataloader __next__)
        data = dummy_data.clone()
        target = dummy_target.clone()
        tracer.mark("data_load_end")

        # Preprocessing
        tracer.mark("preprocess_start")
        # (any CPU-side transforms would go here)
        tracer.mark("preprocess_end")

        # GPU transfer
        tracer.mark("gpu_transfer_start")
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        tracer.mark("gpu_transfer_end")

        # GPU compute (this is the CPU idle window)
        tracer.mark("gpu_compute_start")
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        tracer.mark("gpu_compute_end")

        tracer.end_iteration(0, i, loss.item())

        # Next iteration data load
        tracer.mark("data_load_start")

    tracer.finish()


if __name__ == "__main__":
    example_instrumented_training()
