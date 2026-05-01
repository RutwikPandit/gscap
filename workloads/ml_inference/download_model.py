#!/usr/bin/env python3
"""Download TinyLlama model from HuggingFace."""
from huggingface_hub import snapshot_download
import sys

model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print(f"Downloading {model}...", flush=True)
path = snapshot_download(model)
print(f"Downloaded to: {path}", flush=True)
