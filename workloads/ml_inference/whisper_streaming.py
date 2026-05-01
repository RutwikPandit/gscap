#!/usr/bin/env python3
"""Whisper streaming inference: process audio in chunks to simulate real-time."""
import argparse
import json
import os
import time

import numpy as np
import torch
import whisper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio", required=True)
    p.add_argument("--model_size", default="base")
    p.add_argument("--chunk_seconds", type=float, default=5.0)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.model_size, device=device)

    audio = whisper.load_audio(args.audio)
    sr = 16000
    chunk_samples = int(args.chunk_seconds * sr)
    chunks = [audio[i : i + chunk_samples] for i in range(0, len(audio), chunk_samples)]

    latencies = []
    options = whisper.DecodingOptions(
        fp16=(device == "cuda"),
        without_timestamps=True,
    )
    print(
        f"[whisper] Processing {len(chunks)} chunks of {args.chunk_seconds}s each",
        flush=True,
    )
    for i, chunk in enumerate(chunks):
        t0 = time.perf_counter()
        chunk_padded = whisper.pad_or_trim(chunk)
        mel = whisper.log_mel_spectrogram(chunk_padded).to(device)
        with torch.no_grad():
            _ = whisper.decode(model, mel, options)
        if device == "cuda":
            torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)
        if i % 10 == 0:
            print(f"[whisper] Chunk {i}/{len(chunks)}: {lat:.1f}ms", flush=True)

    summary = {
        "chunks": len(chunks),
        "chunk_seconds": args.chunk_seconds,
        "model_size": args.model_size,
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
        "total_time_s": round(sum(latencies) / 1000, 2),
    }
    with open(os.path.join(args.output_dir, "whisper_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[whisper] Done. Mean={summary['mean_latency_ms']:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
