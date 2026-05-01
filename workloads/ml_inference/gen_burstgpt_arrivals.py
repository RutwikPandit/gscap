#!/usr/bin/env python3
"""
Generate a synthetic BurstGPT-style inter-arrival trace CSV.
We model: API traffic (high rate, bursty) vs conversation traffic (low rate, diurnal).
Regime shifts every ~20 minutes.
Output: CSV with columns [inter_arrival_s] ready to feed into vllm_load_generator.py --trace
"""
import numpy as np, csv, argparse, os

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--duration_s", type=int, default=600, help="Total trace duration in seconds")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)

    # BurstGPT parameters from the paper:
    # API:          Gamma(shape=0.5, scale=4.76) -> mean 2.38s IAT -> ~0.42 rps
    # Conversation: Gamma(shape=0.9, scale=52.6) -> mean 47.3s IAT -> ~0.021 rps
    # Regime shifts every ~20 minutes (1200s)
    # Burstiness: load can 2x within 5 minutes

    iats = []
    t = 0.0
    regime_duration = 1200.0  # 20 minutes per regime
    t_regime_start = 0.0
    current_regime = "api"  # start with API traffic

    while t < args.duration_s:
        # Switch regime every 20 minutes
        if t - t_regime_start > regime_duration:
            t_regime_start = t
            current_regime = "conversation" if current_regime == "api" else "api"

        # Add occasional burst (2x rate for 5-minute window every ~30 min)
        burst = False
        if int(t) % 1800 < 300:  # burst in first 5 min of each 30-min window
            burst = True

        if current_regime == "api":
            shape = 0.5
            scale = 4.76 / (2.0 if burst else 1.0)
        else:
            shape = 0.9
            scale = 52.6 / (2.0 if burst else 1.0)

        iat = np.random.gamma(shape, scale)
        iat = max(iat, 0.01)  # floor at 10ms
        iats.append(iat)
        t += iat

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["inter_arrival_s","regime","t_s"])
        w.writeheader()
        t_acc = 0.0
        regime_start = 0.0
        regime = "api"
        for iat in iats:
            t_acc += iat
            if t_acc - regime_start > regime_duration:
                regime_start = t_acc
                regime = "conversation" if regime == "api" else "api"
            w.writerow({"inter_arrival_s": round(iat,4), "regime": regime, "t_s": round(t_acc,4)})

    total_reqs = len(iats)
    total_t    = sum(iats)
    print(f"Generated {total_reqs} requests over {total_t:.1f}s -> {args.output}")
    print(f"Mean IAT: {total_t/total_reqs:.2f}s  (~{total_reqs/total_t:.3f} rps)")

if __name__ == "__main__":
    main()
