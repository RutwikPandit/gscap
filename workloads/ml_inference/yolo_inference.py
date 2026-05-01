#!/usr/bin/env python3
"""YOLO video inference: process synthetic frames to create multi-stage GPU pipeline."""
import argparse
import json
import os
import time

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_frames", type=int, default=3000)
    p.add_argument("--img_size", type=int, default=640)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")

    latencies = []
    detections = []
    print(f"[yolo] Processing {args.num_frames} synthetic frames", flush=True)

    for i in range(args.num_frames):
        img = np.random.randint(0, 255, (args.img_size, args.img_size, 3), dtype=np.uint8)
        if i % 5 == 0:
            for _ in range(np.random.randint(5, 20)):
                x1, y1 = np.random.randint(0, args.img_size - 100, 2)
                x2, y2 = x1 + np.random.randint(30, 100), y1 + np.random.randint(30, 100)
                img[y1:y2, x1:x2] = np.random.randint(200, 255, 3, dtype=np.uint8)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = model(img, verbose=False)
        torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)
        n_det = len(results[0].boxes) if results else 0
        detections.append(n_det)

        if i % 500 == 0:
            print(
                f"[yolo] Frame {i}/{args.num_frames}: {lat:.1f}ms, {n_det} detections",
                flush=True,
            )

    total_lat_s = sum(latencies) / 1000.0
    summary = {
        "num_frames": args.num_frames,
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
        "mean_detections": round(float(np.mean(detections)), 2),
        "fps": round(args.num_frames / total_lat_s, 1) if total_lat_s > 0 else 0.0,
    }
    with open(os.path.join(args.output_dir, "yolo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[yolo] Done. FPS={summary['fps']}, mean_lat={summary['mean_latency_ms']:.1f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
