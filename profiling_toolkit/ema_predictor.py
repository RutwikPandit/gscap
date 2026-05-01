#!/usr/bin/env python3
"""
ema_predictor.py — Offline EMA predictor for Exp 2 (Predictor Accuracy).

Takes idle window traces from Exp 1 and evaluates how well a simple
Exponential Moving Average predictor matches oracle C-state selection.

This implements the history-table sleep predictor from your proposal:
  "A small history table (8-16 entries) in the PCU records recent idle
   durations, and an EMA predicts the next idle window."

Usage:
    python3 ema_predictor.py --trace results/resnet50_run1/extracted_idle_windows.csv
    python3 ema_predictor.py --trace idle_windows.csv --alpha 0.3 --table_size 16
"""

import argparse
import csv
import os
import sys
import statistics

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


# C-state selection thresholds (from your proposal)
CSTATE_THRESHOLDS = {
    "C6": 0.5,    # >500µs → C6 (deep sleep)
    "C3": 0.05,   # 50-500µs → C3 (sleep)
    "C1": 0.0,    # <50µs → C1 (halt)
}

# C-state power consumption estimates (Watts, typical Xeon)
CSTATE_POWER = {
    "C0": 10.0,   # Active/idle but awake
    "C1": 5.0,    # Halt
    "C3": 1.5,    # Sleep
    "C6": 0.5,    # Deep sleep
}

# C-state entry/exit latency (µs → ms)
CSTATE_LATENCY_MS = {
    "C1": 0.001,  # ~1µs
    "C3": 0.033,  # ~33µs
    "C6": 0.133,  # ~133µs
}


def select_cstate(predicted_duration_ms):
    """Select optimal C-state given predicted idle duration.
    Follows the proposal's policy: C6 for >500µs, C3 for 50-500µs, C1 for <50µs.
    """
    if predicted_duration_ms > CSTATE_THRESHOLDS["C6"]:
        return "C6"
    elif predicted_duration_ms > CSTATE_THRESHOLDS["C3"]:
        return "C3"
    else:
        return "C1"


def oracle_cstate(actual_duration_ms):
    """Oracle: select C-state knowing the actual duration."""
    return select_cstate(actual_duration_ms)


def governor_cstate(actual_duration_ms, reaction_delay_ms=5.0):
    """Simulate reactive governor behavior.
    The governor has a reaction delay (typically 2-10ms) before entering
    any low-power state. For idle windows shorter than the delay, it stays
    at C0/C1.
    """
    if actual_duration_ms < reaction_delay_ms:
        return "C1"  # Governor doesn't react fast enough
    # After reaction delay, governor enters appropriate state
    # but has already wasted the delay period at high power
    remaining = actual_duration_ms - reaction_delay_ms
    return select_cstate(remaining)


class HistoryTablePredictor:
    """History table predictor with EMA, matching the proposal's design.

    Maintains a small circular buffer of recent idle durations and uses
    an exponential moving average to predict the next idle window.
    """

    def __init__(self, table_size=16, alpha=0.3):
        self.table_size = table_size
        self.alpha = alpha
        self.history = []
        self.ema = None

    def predict(self):
        """Return predicted next idle duration in ms."""
        if self.ema is None:
            return 0.5  # Default: assume C6-eligible
        return self.ema

    def update(self, actual_duration_ms):
        """Update history table and EMA with observed duration."""
        self.history.append(actual_duration_ms)
        if len(self.history) > self.table_size:
            self.history.pop(0)

        if self.ema is None:
            self.ema = actual_duration_ms
        else:
            self.ema = self.alpha * actual_duration_ms + (1 - self.alpha) * self.ema


class AdaptiveEMAPredictor:
    """Enhanced predictor that adapts alpha based on prediction error.

    If errors are consistently high, increases alpha (more reactive).
    If errors are low, decreases alpha (more stable).
    """

    def __init__(self, table_size=16, initial_alpha=0.3,
                 alpha_min=0.05, alpha_max=0.8, adapt_rate=0.01):
        self.table_size = table_size
        self.alpha = initial_alpha
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.adapt_rate = adapt_rate
        self.history = []
        self.ema = None
        self.error_ema = 0.0

    def predict(self):
        if self.ema is None:
            return 0.5
        return self.ema

    def update(self, actual_duration_ms):
        # Compute prediction error
        if self.ema is not None:
            error = abs(actual_duration_ms - self.ema)
            self.error_ema = 0.1 * error + 0.9 * self.error_ema

            # Adapt alpha: high error → increase alpha (be more reactive)
            if error > self.error_ema * 1.5:
                self.alpha = min(self.alpha_max, self.alpha + self.adapt_rate)
            elif error < self.error_ema * 0.5:
                self.alpha = max(self.alpha_min, self.alpha - self.adapt_rate)

        self.history.append(actual_duration_ms)
        if len(self.history) > self.table_size:
            self.history.pop(0)

        if self.ema is None:
            self.ema = actual_duration_ms
        else:
            self.ema = self.alpha * actual_duration_ms + (1 - self.alpha) * self.ema


def compute_energy(duration_ms, cstate, reaction_delay_ms=0):
    """Compute energy consumed during an idle window given C-state selection.

    For the governor, the first `reaction_delay_ms` is at C0 power.
    For the predictor, we enter the target state immediately but pay
    transition energy.
    """
    if reaction_delay_ms > 0 and reaction_delay_ms < duration_ms:
        # Governor: waste at C0, then enter state
        energy_waste = (reaction_delay_ms / 1000) * CSTATE_POWER["C0"]
        energy_sleep = ((duration_ms - reaction_delay_ms) / 1000) * CSTATE_POWER[cstate]
        return energy_waste + energy_sleep
    else:
        # Predictor or oracle: enter state immediately
        return (duration_ms / 1000) * CSTATE_POWER[cstate]


def evaluate_predictors(durations, table_sizes=[8, 16], alphas=[0.1, 0.2, 0.3, 0.5],
                         governor_delay_ms=5.0):
    """Evaluate all predictor configurations against oracle and governor."""

    results = {}

    # Oracle
    oracle_energy = 0
    oracle_correct = 0
    oracle_states = []
    for d in durations:
        state = oracle_cstate(d)
        oracle_states.append(state)
        oracle_energy += compute_energy(d, state)
        oracle_correct += 1  # Oracle is always "correct"
    results["oracle"] = {
        "total_energy_j": oracle_energy,
        "accuracy": 1.0,
        "states": oracle_states
    }

    # Default governor (reactive)
    gov_energy = 0
    gov_correct = 0
    gov_states = []
    for d in durations:
        gov_state = governor_cstate(d, governor_delay_ms)
        oracle_state = oracle_cstate(d)
        gov_states.append(gov_state)
        gov_energy += compute_energy(d, gov_state, reaction_delay_ms=governor_delay_ms)
        if gov_state == oracle_state:
            gov_correct += 1
    results["governor"] = {
        "total_energy_j": gov_energy,
        "accuracy": gov_correct / len(durations),
        "states": gov_states
    }

    # EMA predictors with various configurations
    best_config = None
    best_energy = float("inf")

    for ts in table_sizes:
        for alpha in alphas:
            predictor = HistoryTablePredictor(table_size=ts, alpha=alpha)
            pred_energy = 0
            pred_correct = 0
            pred_states = []

            for d in durations:
                predicted = predictor.predict()
                pred_state = select_cstate(predicted)
                oracle_state = oracle_cstate(d)

                pred_states.append(pred_state)
                pred_energy += compute_energy(d, pred_state)

                if pred_state == oracle_state:
                    pred_correct += 1

                predictor.update(d)

            key = f"ema_ts{ts}_a{alpha}"
            results[key] = {
                "total_energy_j": pred_energy,
                "accuracy": pred_correct / len(durations),
                "table_size": ts,
                "alpha": alpha,
                "states": pred_states
            }

            if pred_energy < best_energy:
                best_energy = pred_energy
                best_config = key

    # Adaptive EMA
    adaptive = AdaptiveEMAPredictor(table_size=16, initial_alpha=0.3)
    adapt_energy = 0
    adapt_correct = 0
    adapt_states = []
    for d in durations:
        predicted = adaptive.predict()
        pred_state = select_cstate(predicted)
        oracle_state = oracle_cstate(d)
        adapt_states.append(pred_state)
        adapt_energy += compute_energy(d, pred_state)
        if pred_state == oracle_state:
            adapt_correct += 1
        adaptive.update(d)
    results["adaptive_ema"] = {
        "total_energy_j": adapt_energy,
        "accuracy": adapt_correct / len(durations),
        "states": adapt_states
    }

    return results, best_config


def print_results(results, best_config, durations):
    """Print comparison table."""
    print("\n" + "=" * 80)
    print("Predictor Comparison Results")
    print("=" * 80)

    oracle_energy = results["oracle"]["total_energy_j"]

    print(f"\n{'Config':<25} {'Energy (J)':>12} {'vs Oracle':>12} {'vs Gov':>12} {'Accuracy':>10}")
    print("-" * 75)

    gov_energy = results["governor"]["total_energy_j"]

    for name, res in sorted(results.items(), key=lambda x: x[1]["total_energy_j"]):
        energy = res["total_energy_j"]
        vs_oracle = ((energy - oracle_energy) / oracle_energy * 100) if oracle_energy > 0 else 0
        vs_gov = ((gov_energy - energy) / gov_energy * 100) if gov_energy > 0 else 0
        accuracy = res["accuracy"]
        marker = " ← BEST" if name == best_config else ""
        marker = " ← ORACLE" if name == "oracle" else marker
        marker = " ← GOVERNOR" if name == "governor" else marker

        print(f"  {name:<23} {energy:>10.4f}  {vs_oracle:>+10.1f}%  {vs_gov:>+10.1f}%  {accuracy:>8.1%}{marker}")

    # Key takeaway
    best_res = results[best_config]
    savings_vs_gov = (gov_energy - best_res["total_energy_j"]) / gov_energy * 100
    gap_to_oracle = (best_res["total_energy_j"] - oracle_energy) / oracle_energy * 100

    print(f"\nKey Findings:")
    print(f"  Best predictor: {best_config}")
    print(f"  Energy savings vs governor: {savings_vs_gov:.1f}%")
    print(f"  Gap to oracle: {gap_to_oracle:.1f}%")
    print(f"  C-state accuracy: {best_res['accuracy']:.1%}")


def plot_results(results, durations, output_dir):
    """Generate comparison plots."""
    if not HAS_MATPLOTLIB:
        return

    os.makedirs(output_dir, exist_ok=True)

    # 1. Energy comparison bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    names = sorted(results.keys(), key=lambda x: results[x]["total_energy_j"])
    energies = [results[n]["total_energy_j"] for n in names]
    colors = ['green' if n == 'oracle' else 'red' if n == 'governor' else 'steelblue'
              for n in names]

    bars = ax.barh(names, energies, color=colors, alpha=0.8, edgecolor='black')
    ax.set_xlabel("Total Energy (J)")
    ax.set_title("Predictor Energy Comparison")
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "predictor_energy_comparison.png"), dpi=150)
    plt.close()

    # 2. C-state selection timeline (first 100 iterations)
    n_show = min(100, len(durations))
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    state_to_num = {"C1": 1, "C3": 3, "C6": 6}
    x = range(n_show)

    for ax, (name, label) in zip(axes, [
        ("oracle", "Oracle"),
        ("governor", "Governor"),
        (list(results.keys())[-2], "Best EMA")  # Pick a predictor
    ]):
        if name in results:
            states = results[name]["states"][:n_show]
            nums = [state_to_num.get(s, 0) for s in states]
            ax.step(x, nums, where='post', linewidth=1)
            ax.set_ylabel("C-state")
            ax.set_title(label)
            ax.set_yticks([1, 3, 6])
            ax.set_yticklabels(["C1", "C3", "C6"])
            ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Iteration")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cstate_selection_comparison.png"), dpi=150)
    plt.close()

    print(f"  Plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="EMA predictor evaluation for Exp 2")
    parser.add_argument("--trace", type=str, required=True,
                        help="Path to idle window CSV (from instrumentation)")
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5],
                        help="EMA alpha values to test")
    parser.add_argument("--table_size", type=int, nargs="+", default=[8, 16],
                        help="History table sizes to test")
    parser.add_argument("--governor_delay_ms", type=float, default=5.0,
                        help="Governor reaction delay in ms (default: 5)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for plots")
    args = parser.parse_args()

    # Load trace
    data = []
    with open(args.trace) as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)

    # Find duration column
    dur_col = None
    for col in ["duration_ms", "idle_duration_ms", "dur_ms"]:
        if col in data[0]:
            dur_col = col
            break
    if dur_col is None:
        print("ERROR: Could not find duration column in trace CSV")
        print(f"  Available columns: {list(data[0].keys())}")
        sys.exit(1)

    durations = [float(row[dur_col]) for row in data]
    print(f"Loaded {len(durations)} idle windows from {args.trace}")
    print(f"  Duration range: {min(durations):.3f} — {max(durations):.3f} ms")

    # Evaluate
    results, best_config = evaluate_predictors(
        durations,
        table_sizes=args.table_size,
        alphas=args.alpha,
        governor_delay_ms=args.governor_delay_ms
    )

    print_results(results, best_config, durations)

    # Plot
    output_dir = args.output or os.path.join(os.path.dirname(args.trace), "predictor_analysis")
    plot_results(results, durations, output_dir)


if __name__ == "__main__":
    main()
