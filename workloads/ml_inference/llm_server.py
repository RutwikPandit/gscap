#!/usr/bin/env python3
"""
Lightweight LLM inference server using HuggingFace Transformers.
Drop-in replacement for vLLM API for C-state experiments.
Compatible with P100 (SM 6.0) and any GPU.

Mimics the /v1/completions endpoint.
"""
import torch, time, json, threading, argparse, os, sys
from transformers import AutoTokenizer, AutoModelForCausalLM
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

app = FastAPI()
model = None
tokenizer = None
model_lock = threading.Lock()

class CompletionRequest(BaseModel):
    model: str = "default"
    prompt: str
    max_tokens: int = 64
    temperature: float = 0.0
    stream: bool = False
    stop: list = []

class CompletionChoice(BaseModel):
    text: str
    index: int
    finish_reason: str

class CompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class CompletionResponse(BaseModel):
    id: str = "cmpl-1"
    object: str = "text_completion"
    created: int = 0
    model: str = "default"
    choices: list
    usage: dict

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/v1/models")
def list_models():
    return {"data": [{"id": "default", "object": "model"}]}

@app.post("/v1/completions")
def completions(req: CompletionRequest):
    global model, tokenizer
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    with model_lock:
        t0 = time.time()
        inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs.input_ids.shape[1]

        gen_kwargs = {
            "max_new_tokens": req.max_tokens,
            "do_sample": req.temperature > 0.0,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if req.temperature > 0.0:
            gen_kwargs["temperature"] = req.temperature

        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        completion_len = len(new_tokens)

    return {
        "id": f"cmpl-{int(time.time()*1000)}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": "default",
        "choices": [{"text": text, "index": 0, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_len,
            "total_tokens": prompt_len + completion_len
        }
    }

def load_model(model_name, dtype_str, device):
    global model, tokenizer
    print(f"[server] Loading tokenizer: {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if dtype_str == "half" else torch.float32
    print(f"[server] Loading model ({dtype_str}) on {device}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device == "auto" else None,
        low_cpu_mem_usage=True
    )
    if device != "auto":
        model = model.to(device)
    model.eval()
    print(f"[server] Model loaded. Device: {next(model.parameters()).device}", flush=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--dtype", default="half", choices=["half","float"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    load_model(args.model, args.dtype, args.device)

    # Warmup
    print("[server] Warming up...", flush=True)
    with model_lock:
        inp = tokenizer("Hello", return_tensors="pt").to(model.device)
        with torch.no_grad():
            model.generate(**inp, max_new_tokens=5, pad_token_id=tokenizer.eos_token_id)
    print(f"[server] Ready on http://{args.host}:{args.port}", flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

if __name__ == "__main__":
    main()
