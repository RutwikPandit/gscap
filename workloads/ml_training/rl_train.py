"""
E7: RLHF / GRPO Training Pipeline (RL Workload)
================================================
Uses TRL's GRPOTrainer (Group Relative Policy Optimization), the modern
successor to PPOTrainer in trl >= 1.0. GRPO shares PPO's three-phase
per-iteration structure:

  Phase 1 -- Generation : policy autoregressively generates N completions
             per prompt (many short GPU kernels, one per token).
  Phase 2 -- Reward scoring : reward function scores each completion
             (batch forward pass, duration varies with response length).
  Phase 3 -- Policy update : GRPO loss backward + optimizer step
             (standard training loop, long predictable idle windows).

This phase alternation is the key source of non-stationarity for the
cpuidle governor stress experiment (E7 in experiment_plan_v2.md).

Usage (inside rl_venv):
  python rl_train.py [--steps 50] [--output_dir ./rl_output]
                     [--num_generations 4] [--max_completion_length 128]
                     [--batch_size 4] [--model TinyLlama/TinyLlama-1.1B-Chat-v1.0]
"""

import argparse
import json
import time
from datetime import datetime

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl import GRPOConfig, GRPOTrainer


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------

def reward_length_preference(completions, **kwargs):
    """
    Phase 2 reward: reward longer responses up to a ceiling.
    Simple CPU-side computation so Phase 2 remains a pure GPU forward pass
    when using a neural reward model -- here we use a heuristic to keep
    the script self-contained without a second model.
    """
    target_len = 80  # tokens, sweet spot
    rewards = []
    for completion in completions:
        n = len(completion.split())
        # Triangle reward: rises to target_len then falls off slowly.
        if n <= target_len:
            r = n / target_len
        else:
            r = max(0.0, 1.0 - (n - target_len) / target_len)
        rewards.append(float(r))
    return rewards


def reward_keyword_presence(completions, **kwargs):
    """
    Secondary reward: small bonus for completions containing helpful keywords.
    Produces a binary signal that creates bimodal reward distribution.
    """
    keywords = ["because", "therefore", "however", "moreover", "first", "second"]
    rewards = []
    for completion in completions:
        lower = completion.lower()
        hits = sum(1 for kw in keywords if kw in lower)
        rewards.append(min(1.0, hits * 0.2))
    return rewards


def combined_reward(completions, **kwargs):
    """Weighted combination of the two reward signals."""
    r_len = reward_length_preference(completions, **kwargs)
    r_kw  = reward_keyword_presence(completions, **kwargs)
    return [0.7 * a + 0.3 * b for a, b in zip(r_len, r_kw)]


# ---------------------------------------------------------------------------
# Phase-logging callback
# ---------------------------------------------------------------------------

class PhaseTimestampCallback(TrainerCallback):
    """
    Records wall-clock timestamps at every step boundary.

    Output: JSON-lines file at {output_dir}/phase_timestamps.jsonl
    Each line: {"step": int, "event": str, "time": float (epoch seconds)}
    """

    def __init__(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        self.logfile = open(os.path.join(output_dir, "phase_timestamps.jsonl"), "w")

    def _log(self, event: str, state: TrainerState):
        record = {"step": state.global_step, "event": event, "time": time.time()}
        self.logfile.write(json.dumps(record) + "\n")
        self.logfile.flush()

    def on_step_begin(self, args: TrainingArguments, state: TrainerState,
                      control: TrainerControl, **kwargs):
        self._log("step_begin", state)

    def on_step_end(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        self._log("step_end", state)

    def on_train_end(self, args: TrainingArguments, state: TrainerState,
                     control: TrainerControl, **kwargs):
        self.logfile.close()


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

PROMPTS = [
    "Explain why the sky is blue in simple terms.",
    "What are the benefits of regular exercise?",
    "Describe how a computer processes instructions.",
    "Why is sleep important for cognitive performance?",
    "How does inflation affect everyday consumers?",
    "What is the difference between a virus and a bacterium?",
    "Explain the concept of supply and demand.",
    "Why do we dream during sleep?",
    "How does photosynthesis work?",
    "What causes climate change?",
    "Describe the water cycle.",
    "Why is biodiversity important for ecosystems?",
    "Explain how vaccines work.",
    "What is the role of the central bank in an economy?",
    "How does the internet route data packets?",
    "Why do some animals migrate seasonally?",
    "Explain the difference between RAM and storage.",
    "What causes ocean tides?",
    "How does the human immune system fight infections?",
    "Why is critical thinking important?",
    "Explain how neural networks learn.",
    "What is the Doppler effect?",
    "How does GPS determine your location?",
    "Why are rainforests called the lungs of the Earth?",
    "Explain the greenhouse effect.",
    "What causes earthquakes?",
    "How do plants absorb water from the soil?",
    "Why does iron rust?",
    "Explain the concept of entropy.",
    "How does sound travel through different media?",
    "What is the difference between speed and velocity?",
    "Why do stars twinkle but planets do not?",
    "How does a jet engine work?",
    "Explain the concept of opportunity cost.",
    "Why is handwashing effective against diseases?",
    "How do electric motors generate motion?",
    "Explain what causes thunder and lightning.",
    "Why do we feel pain?",
    "How does language shape thought?",
    "What is machine learning?",
    "Explain how black holes form.",
    "Why do we have seasons?",
    "How does the stock market work?",
    "Explain what DNA is and why it matters.",
    "Why do metals conduct electricity?",
    "How does a refrigerator keep food cold?",
    "Explain the theory of relativity in simple terms.",
    "Why do languages change over time?",
    "How does the brain store memories?",
    "What is quantum mechanics?",
]


def build_dataset(tokenizer, num_prompts: int = 200) -> Dataset:
    """
    Build a small prompt dataset. Repeat the base prompts to reach num_prompts.
    Prompts are formatted with the TinyLlama chat template.
    """
    raw_prompts = []
    for i in range(num_prompts):
        text = PROMPTS[i % len(PROMPTS)]
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        raw_prompts.append(formatted)
    return Dataset.from_dict({"prompt": raw_prompts})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="E7 RLHF/GRPO Training (RL Workload)")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--steps", type=int, default=50,
                        help="Number of GRPO update steps")
    parser.add_argument("--output_dir", default="./rl_output")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Prompts per step (per_device_train_batch_size)")
    parser.add_argument("--num_generations", type=int, default=4,
                        help="Completions generated per prompt (Group size G)")
    parser.add_argument("--max_completion_length", type=int, default=128,
                        help="Max tokens per generated completion")
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank (reduces trainable params, fits in 12GB P100)")
    parser.add_argument("--lora_alpha", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()
    start_wall = time.time()
    print(f"[{datetime.now().isoformat()}] E7 RL workload starting")
    print(f"  model               : {args.model}")
    print(f"  steps               : {args.steps}")
    print(f"  batch_size          : {args.batch_size}")
    print(f"  num_generations     : {args.num_generations}")
    print(f"  max_completion_len  : {args.max_completion_length}")
    print(f"  lora_r              : {args.lora_r}")
    print(f"  output_dir          : {args.output_dir}")

    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device              : {device}")
    if device == "cuda":
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}              : {props.name} ({props.total_memory // 1024**2} MB)")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    print(f"\n[{datetime.now().isoformat()}] Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    num_prompts = args.steps * args.batch_size * 2  # 2x so we don't run out
    print(f"[{datetime.now().isoformat()}] Building dataset ({num_prompts} prompts) ...")
    dataset = build_dataset(tokenizer, num_prompts=num_prompts)
    print(f"  dataset size: {len(dataset)}")

    # ------------------------------------------------------------------
    # GRPO config
    # Note: GRPO is the modern trl (>=1.0) equivalent of PPO.
    # It has the same three-phase per-iteration structure:
    #   generate -> score -> update
    # which is precisely what E7 needs for governor stress testing.
    # ------------------------------------------------------------------
    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.steps,
        per_device_train_batch_size=args.batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        # Gradient checkpointing saves activation memory (needed on 12GB P100)
        gradient_checkpointing=True,
        # No KL penalty -- pure reward maximization for a clean signal
        beta=0.0,
        # fp16 for speed on P100/V100
        fp16=torch.cuda.is_available(),
        # Logging
        logging_steps=1,
        log_completions=False,
        report_to="none",
        # Reproducibility
        seed=42,
        # Disable saving (matches nosave experiments)
        save_strategy="no",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    # ------------------------------------------------------------------
    # LoRA config -- keeps optimizer states small enough for 12GB P100
    # ------------------------------------------------------------------
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ------------------------------------------------------------------
    # Phase timestamp callback
    # ------------------------------------------------------------------
    phase_cb = PhaseTimestampCallback(args.output_dir)

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    print(f"[{datetime.now().isoformat()}] Initializing GRPOTrainer (with LoRA r={args.lora_r}) ...")
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=combined_reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[phase_cb],
    )

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print(f"[{datetime.now().isoformat()}] Starting GRPO training loop ...")
    print("  Each iteration: [Phase 1: generate] -> [Phase 2: reward] -> [Phase 3: update]")
    print()

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n[{datetime.now().isoformat()}] Training complete")
    print(f"  Total training time : {elapsed:.1f}s")
    print(f"  Steps completed     : {args.steps}")
    print(f"  s/step (avg)        : {elapsed / args.steps:.2f}")
    print(f"  Phase timestamps    : {args.output_dir}/phase_timestamps.jsonl")

    # Write run summary
    summary = {
        "workload": "E7_RL_GRPO",
        "model": args.model,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "device": device,
        "elapsed_s": elapsed,
        "steps_per_s": args.steps / elapsed,
        "timestamp": datetime.now().isoformat(),
    }
    summary_path = os.path.join(args.output_dir, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Run summary         : {summary_path}")


if __name__ == "__main__":
    main()
