#!/usr/bin/env python3
"""
E5: Synthetic load generator for vLLM inference serving experiment.

Sends requests to the vLLM OpenAI-compatible API with:
  - Poisson-distributed inter-arrival times (exponential gaps)
  - Variable prompt lengths drawn from a configurable distribution
  - Variable max_tokens per request
  - Full request-level timing logging (arrival, TTFT, completion)

Usage:
    # Basic: 2 req/s for 5 minutes
    python vllm_load_generator.py --rate 2.0 --duration 300

    # Sweep all rates defined in the experiment plan
    for RATE in 0.5 1 2 5 10; do
        python vllm_load_generator.py --rate $RATE --duration 120 \\
            --output results_rate${RATE}.jsonl
    done
"""

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---- Shared word bank for generating prompts of arbitrary length ----
_WORD_BANK = (
    "the quick brown fox jumps over the lazy dog and the cat sat on the mat "
    "machine learning artificial intelligence neural network deep learning "
    "transformer attention mechanism language model inference serving latency "
    "compute memory bandwidth kernel scheduling cpu idle c-state power energy "
    "python cuda pytorch vllm tokenizer embedding gradient optimizer batch "
    "sequence generation decoding prefill autoregressive token sampling "
    "temperature top-p nucleus beam search greedy strategy policy reward "
    "science research experiment measurement profiling tracing analysis "
).split()


def generate_prompt(num_tokens: int) -> str:
    """Return a pseudo-random English-like prompt of approximately `num_tokens` words."""
    words = random.choices(_WORD_BANK, k=num_tokens)
    words[0] = words[0].capitalize()
    return " ".join(words)


@dataclass
class RequestResult:
    request_id: int
    prompt_len: int       # tokens (approximate: words)
    max_tokens: int
    arrival_time: float   # seconds since experiment start
    send_time: float      # when HTTP request was actually sent
    first_token_time: Optional[float]  # TTFT: seconds from send to first token
    completion_time: Optional[float]  # total latency: seconds from send to last token
    num_output_tokens: int
    success: bool
    error: Optional[str]


def send_request(
    server_url: str,
    model: str,
    request_id: int,
    prompt: str,
    max_tokens: int,
    t_arrival: float,
    t_experiment_start: float,
    timeout: float,
) -> RequestResult:
    """Send a single completion request; return timing results."""
    t_send = time.monotonic()
    t_first_token = None
    num_output = 0
    error_msg = None
    success = False

    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.8,
        "top_p": 0.95,
        "stream": False,  # set to True for streaming (see streaming variant below)
    }

    try:
        resp = requests.post(
            f"{server_url}/v1/completions",
            json=payload,
            timeout=timeout,
        )
        t_first_token = time.monotonic()  # non-streaming: first token == completion
        resp.raise_for_status()
        data = resp.json()
        num_output = data["usage"]["completion_tokens"]
        t_completion = time.monotonic()
        success = True
    except Exception as exc:
        t_completion = time.monotonic()
        error_msg = str(exc)

    return RequestResult(
        request_id=request_id,
        prompt_len=len(prompt.split()),
        max_tokens=max_tokens,
        arrival_time=t_arrival - t_experiment_start,
        send_time=t_send - t_experiment_start,
        first_token_time=(t_first_token - t_send) if t_first_token else None,
        completion_time=t_completion - t_send,
        num_output_tokens=num_output,
        success=success,
        error=error_msg,
    )


def run_load_generator(
    server_url: str,
    model: str,
    rate: float,
    duration: float,
    prompt_len_min: int,
    prompt_len_max: int,
    max_tokens_min: int,
    max_tokens_max: int,
    output_path: Path,
    max_concurrent: int,
    timeout: float,
    seed: int,
) -> List[RequestResult]:
    """
    Generate Poisson-distributed requests for `duration` seconds at `rate` req/s.
    """
    rng = np.random.default_rng(seed)
    results: List[RequestResult] = []

    t_start = time.monotonic()
    t_next_arrival = t_start  # first request arrives immediately

    request_id = 0
    futures = {}

    log.info(
        "Load generator starting: rate=%.2f req/s, duration=%.0fs, "
        "prompt_len=[%d,%d], max_tokens=[%d,%d]",
        rate, duration, prompt_len_min, prompt_len_max,
        max_tokens_min, max_tokens_max,
    )

    with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
        while True:
            now = time.monotonic()

            # Check if we've exceeded the experiment duration
            if now - t_start >= duration:
                break

            # Check if it's time to send the next request
            if now >= t_next_arrival:
                prompt_len = int(rng.integers(prompt_len_min, prompt_len_max + 1))
                max_tok = int(rng.integers(max_tokens_min, max_tokens_max + 1))
                prompt = generate_prompt(prompt_len)

                fut = pool.submit(
                    send_request,
                    server_url=server_url,
                    model=model,
                    request_id=request_id,
                    prompt=prompt,
                    max_tokens=max_tok,
                    t_arrival=t_next_arrival,
                    t_experiment_start=t_start,
                    timeout=timeout,
                )
                futures[fut] = request_id
                request_id += 1

                # Schedule next arrival: exponential inter-arrival time (Poisson process)
                inter_arrival = rng.exponential(1.0 / rate)
                t_next_arrival += inter_arrival

                log.debug(
                    "Dispatched request %d (prompt_len=%d, max_tokens=%d), "
                    "next arrival in %.3fs",
                    request_id - 1, prompt_len, max_tok, inter_arrival,
                )
            else:
                # Sleep until next arrival (or 1ms check interval)
                time.sleep(min(t_next_arrival - now, 0.001))

        log.info("Waiting for %d in-flight requests to complete...", len(futures))
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            status = "OK" if res.success else f"ERR:{res.error}"
            log.info(
                "req %4d | prompt=%3d | max_tok=%3d | "
                "arrival=%.3fs | latency=%.3fs | out=%3d tok | %s",
                res.request_id, res.prompt_len, res.max_tokens,
                res.arrival_time, res.completion_time or -1,
                res.num_output_tokens, status,
            )

    # Sort by request_id for clean output
    results.sort(key=lambda r: r.request_id)

    # Write JSONL output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")

    # Print summary
    n_ok = sum(r.success for r in results)
    latencies = [r.completion_time for r in results if r.success and r.completion_time]
    log.info(
        "Done: %d requests, %d succeeded, %d failed",
        len(results), n_ok, len(results) - n_ok,
    )
    if latencies:
        lat = np.array(latencies)
        log.info(
            "Latency (s): mean=%.3f  p50=%.3f  p90=%.3f  p99=%.3f  max=%.3f",
            lat.mean(), np.percentile(lat, 50), np.percentile(lat, 90),
            np.percentile(lat, 99), lat.max(),
        )
    log.info("Results written to %s", output_path)
    return results


def wait_for_server(server_url: str, timeout: float = 120.0) -> None:
    """Block until the vLLM server is healthy or timeout expires."""
    deadline = time.monotonic() + timeout
    log.info("Waiting for vLLM server at %s ...", server_url)
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{server_url}/health", timeout=5)
            if r.status_code == 200:
                log.info("Server is ready.")
                return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM server at {server_url} did not become ready in {timeout}s")


def main():
    parser = argparse.ArgumentParser(
        description="Synthetic Poisson load generator for vLLM (E5 experiment)"
    )
    parser.add_argument("--server", default="http://localhost:8000",
                        help="vLLM server base URL")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Model name to use in requests")
    parser.add_argument("--rate", type=float, default=2.0,
                        help="Request arrival rate in req/s (Poisson mean)")
    parser.add_argument("--duration", type=float, default=300.0,
                        help="Total experiment duration in seconds")
    parser.add_argument("--prompt-len-min", type=int, default=32,
                        help="Minimum prompt length in words/tokens")
    parser.add_argument("--prompt-len-max", type=int, default=512,
                        help="Maximum prompt length in words/tokens")
    parser.add_argument("--max-tokens-min", type=int, default=64,
                        help="Minimum output tokens per request")
    parser.add_argument("--max-tokens-max", type=int, default=256,
                        help="Maximum output tokens per request")
    parser.add_argument("--max-concurrent", type=int, default=32,
                        help="Max concurrent in-flight requests")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="Per-request HTTP timeout in seconds")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSONL file (default: auto-named with rate/timestamp)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--wait-server", action="store_true",
                        help="Wait for server to become ready before sending requests")
    parser.add_argument("--wait-timeout", type=float, default=120.0,
                        help="Seconds to wait for server startup")
    args = parser.parse_args()

    if args.wait_server:
        wait_for_server(args.server, args.wait_timeout)

    if args.output is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.output = f"vllm_results/rate{args.rate:.1f}_dur{int(args.duration)}_{ts}.jsonl"

    run_load_generator(
        server_url=args.server,
        model=args.model,
        rate=args.rate,
        duration=args.duration,
        prompt_len_min=args.prompt_len_min,
        prompt_len_max=args.prompt_len_max,
        max_tokens_min=args.max_tokens_min,
        max_tokens_max=args.max_tokens_max,
        output_path=Path(args.output),
        max_concurrent=args.max_concurrent,
        timeout=args.timeout,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
