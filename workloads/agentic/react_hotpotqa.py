#!/usr/bin/env python3
"""
Workload A1: ReAct agent on HotpotQA.

Uses vLLM's OpenAI-compatible API. The agent iteratively:
  1. Calls the LLM to decide next action (Thought + Action)
  2. Calls the Wikipedia API as a tool (CPU-side)
  3. Feeds the observation back into the next LLM call

This creates the bursty GPU-idle / CPU-active pattern studied in the papers.

Requirements:
  pip install openai requests wikipedia-api

Usage:
  # Start vLLM server first (see instructions.md)
  python3 react_hotpotqa.py \
      --vllm_url http://localhost:8000 \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --num_tasks 20 \
      --output traces/A1_run1 \
      --max_steps 8
"""
import os, json, time, argparse, requests, re, sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import optimizations.qos_manager as qos_mod
import optimizations.batch_aligner as aligner_mod

try:
    from openai import OpenAI
except ImportError:
    sys.exit("ERROR: openai package not found. Run: pip install openai")

# ---------------------------------------------------------------------------
# Minimal HotpotQA questions embedded (no download needed for smoke test)
# ---------------------------------------------------------------------------
HOTPOTQA_SAMPLE = [
    {"id": "5a8b57f25542995d1e6f1371", "question": "Were Scott Derrickson and Ed Wood of the same nationality?", "answer": "yes"},
    {"id": "5abc516b554299700f26c951", "question": "What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?", "answer": "Chief of Protocol"},
    {"id": "5a8c7595554299585d9e36b6", "question": "What nationality was James Henry Miller's wife?", "answer": "American"},
    {"id": "5a7a06935542990198eaf050", "question": "Which band was formed first, Blind Faith or Crosby, Stills, Nash & Young?", "answer": "Crosby, Stills, Nash & Young"},
    {"id": "5a8f44ab5542992097ad2f0c", "question": "Musician and satirist Allie Goertz wrote a song about the \"The Simpsons\" character Milhouse, who was named after a former president. What was this former president's last name?", "answer": "Nixon"},
    {"id": "5a89c14f5542993b751ca98a", "question": "What film directed by James Cameron was a massive box office hit and won numerous awards?", "answer": "Titanic"},
    {"id": "5abc516b554299700f26c952", "question": "Which country is larger in area, Canada or the United States?", "answer": "Canada"},
    {"id": "5abc516b554299700f26c953", "question": "Is Python or Java older as a programming language?", "answer": "Python"},
    {"id": "5abc516b554299700f26c954", "question": "Who was the first person to walk on the Moon?", "answer": "Neil Armstrong"},
    {"id": "5abc516b554299700f26c955", "question": "What is the capital of Australia?", "answer": "Canberra"},
    {"id": "5abc516b554299700f26c956", "question": "Who invented the telephone?", "answer": "Alexander Graham Bell"},
    {"id": "5abc516b554299700f26c957", "question": "What is the largest ocean on Earth?", "answer": "Pacific Ocean"},
    {"id": "5abc516b554299700f26c958", "question": "In what year did World War II end?", "answer": "1945"},
    {"id": "5abc516b554299700f26c959", "question": "What element has the chemical symbol Fe?", "answer": "Iron"},
    {"id": "5abc516b554299700f26c960", "question": "Who wrote the play Hamlet?", "answer": "William Shakespeare"},
    {"id": "5abc516b554299700f26c961", "question": "What is the speed of light in km/s?", "answer": "299792"},
    {"id": "5abc516b554299700f26c962", "question": "How many planets are in our solar system?", "answer": "8"},
    {"id": "5abc516b554299700f26c963", "question": "What is the tallest mountain in the world?", "answer": "Mount Everest"},
    {"id": "5abc516b554299700f26c964", "question": "Who painted the Mona Lisa?", "answer": "Leonardo da Vinci"},
    {"id": "5abc516b554299700f26c965", "question": "What gas do plants absorb from the atmosphere?", "answer": "Carbon dioxide"},
]

# ---------------------------------------------------------------------------
# Wikipedia tool (CPU-side, creates the bursty pattern)
# ---------------------------------------------------------------------------
def wikipedia_search(query: str, sentences: int = 3) -> str:
    """Call Wikipedia API - this is the CPU-bound tool call."""
    tool_start = time.time()
    try:
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": query,
            "srlimit": 1,
        }
        resp = requests.get("https://en.wikipedia.org/w/api.php",
                            params=params, timeout=10)
        results = resp.json().get("query", {}).get("search", [])
        if not results:
            return f"[no results for: {query}]"

        title = results[0]["title"]
        # Get extract
        params2 = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exsentences": sentences,
            "exintro": True,
            "explaintext": True,
            "titles": title,
        }
        resp2 = requests.get("https://en.wikipedia.org/w/api.php",
                             params=params2, timeout=10)
        pages = resp2.json().get("query", {}).get("pages", {})
        extract = next(iter(pages.values())).get("extract", "No extract.")
        tool_duration = time.time() - tool_start
        return extract[:500]  # truncate to keep context short
    except Exception as e:
        tool_duration = time.time() - tool_start
        return f"[search error: {e}]"

# ---------------------------------------------------------------------------
# ReAct system prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a ReAct agent. You solve questions by alternating Thought, Action, and Observation steps.

Format your response EXACTLY as:
Thought: <your reasoning>
Action: Search[<search query>]

Or if you know the answer:
Thought: <your reasoning>
Action: Finish[<your answer>]

Only output one Thought+Action per response. Be concise."""

def parse_action(text: str):
    """Parse Action from LLM output."""
    m = re.search(r'Action:\s*(Search|Finish)\[([^\]]*)\]', text, re.IGNORECASE)
    if m:
        return m.group(1).lower(), m.group(2).strip()
    # Fallback: if model says Finish without brackets
    if "finish" in text.lower():
        ans = re.search(r'[Ff]inish[:\s]+(.+)', text)
        if ans:
            return "finish", ans.group(1).strip()
    return "search", text[:100]

# ---------------------------------------------------------------------------
# Main ReAct loop
# ---------------------------------------------------------------------------
def run_react_task(client, model: str, question: str, max_steps: int, log: list, enable_qos: bool, run_t0: float, task_idx: int):
    """Run one ReAct task. Returns (answer, steps_taken, total_llm_calls, total_tool_calls)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Question: {question}"}
    ]
    context = ""
    llm_calls = 0
    tool_calls = 0

    for step in range(max_steps):
        # ---- LLM inference call ----
        llm_start = time.time()
        try:
            if aligner_mod.aligner is not None:
                aligner_mod.aligner.wait_for_alignment()

            # Only manage pm_qos when Approach A is explicitly enabled.
            # The baseline and concurrency sweep must not touch QoS state.
            if enable_qos:
                qos_mod.qos.allow_deep_sleep()
            
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=256,
                temperature=0.0,
            )
            llm_text = completion.choices[0].message.content
            llm_duration = time.time() - llm_start
            input_tokens  = completion.usage.prompt_tokens
            output_tokens = completion.usage.completion_tokens
        except Exception as e:
            if enable_qos:
                qos_mod.qos.require_low_latency() # Restore low latency
            llm_end = time.time()
            llm_duration = llm_end - llm_start
            log.append({
                "type": "llm_error",
                "task_idx": task_idx,
                "step": step,
                "duration_s": round(llm_duration, 4),
                "ts_start_s": round(llm_start - run_t0, 6),
                "ts_end_s": round(llm_end - run_t0, 6),
                "error": str(e),
            })
            print(f"  [LLM error step {step}]: {e}", flush=True)
            break
            
        if enable_qos:
            qos_mod.qos.require_low_latency() # Restore low latency
        llm_calls += 1

        log.append({
            "type": "llm",
            "task_idx": task_idx,
            "step": step,
            "duration_s": round(llm_duration, 4),
            "ts_start_s": round(llm_start - run_t0, 6),
            "ts_end_s": round((llm_start + llm_duration) - run_t0, 6),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })

        messages.append({"role": "assistant", "content": llm_text})

        # ---- Parse action ----
        action_type, action_arg = parse_action(llm_text)

        if action_type == "finish":
            return action_arg, step + 1, llm_calls, tool_calls

        # ---- Tool call: Wikipedia search (CPU-side) ----
        tool_start = time.time()
        observation = wikipedia_search(action_arg)
        tool_duration = time.time() - tool_start
        tool_calls += 1

        log.append({
            "type": "tool",
            "task_idx": task_idx,
            "step": step,
            "tool": "wikipedia_search",
            "query": action_arg,
            "duration_s": round(tool_duration, 4),
            "ts_start_s": round(tool_start - run_t0, 6),
            "ts_end_s": round((tool_start + tool_duration) - run_t0, 6),
            "result_len": len(observation),
        })

        obs_text = f"Observation: {observation}"
        messages.append({"role": "user", "content": obs_text})

    return "TIMEOUT", max_steps, llm_calls, tool_calls

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_url", default="http://localhost:8000")
    p.add_argument("--model",    default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--num_tasks", type=int, default=10)
    p.add_argument("--max_steps", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agent threads")
    p.add_argument("--enable_qos", action="store_true", help="Enable Application-Driven C-State Hinting (Approach A)")
    p.add_argument("--enable_aligner", action="store_true", help="Enable Dynamic Batch Alignment (Approach C)")
    p.add_argument("--output",    default="traces/A1")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)

    client = OpenAI(base_url=f"{args.vllm_url}/v1", api_key="dummy")

    questions = (HOTPOTQA_SAMPLE * ((args.num_tasks // len(HOTPOTQA_SAMPLE)) + 1))[:args.num_tasks]
    all_logs = []
    results  = []

    if args.enable_qos:
        qos_mod.qos.require_low_latency() # Start by requiring low latency
        print("[A1-ReAct] QoS Manager Enabled")
    if args.enable_aligner:
        aligner_mod.aligner = aligner_mod.DynamicBatchAligner(batch_size=args.concurrency, timeout=0.05)
        print("[A1-ReAct] Dynamic Batch Aligner Enabled")

    print(f"[A1-ReAct] Running {len(questions)} tasks, max_steps={args.max_steps}, concurrency={args.concurrency}", flush=True)
    run_start = time.time()

    def process_task(i, q):
        task_log = []
        t0 = time.time()
        answer, steps, llm_calls, tool_calls = run_react_task(
            client, args.model, q["question"], args.max_steps, task_log, args.enable_qos, run_start, i
        )
        duration = time.time() - t0
        result = {
            "task_id": q["id"],
            "question": q["question"],
            "expected": q["answer"],
            "predicted": answer,
            "steps": steps,
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "duration_s": round(duration, 3),
        }
        return i, q, result, task_log

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_task, i, q): i for i, q in enumerate(questions)}
        for future in as_completed(futures):
            i, q, result, task_log = future.result()
            results.append(result)
            all_logs.extend(task_log)
            print(f"  Task {i+1}/{len(questions)}: {q['question'][:60]}... -> {result['steps']} steps, {result['duration_s']:.1f}s", flush=True)

    total_time = time.time() - run_start
    if args.enable_qos:
        qos_mod.qos.allow_deep_sleep() # Clean up

    # Write outputs
    with open(os.path.join(args.output, "task_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.output, "event_log.jsonl"), "w") as f:
        for entry in all_logs:
            f.write(json.dumps(entry) + "\n")

    summary = {
        "workload": "A1_ReAct_HotpotQA",
        "num_tasks": len(questions),
        "total_duration_s": round(total_time, 3),
        "avg_duration_s": round(total_time / len(questions), 3),
        "total_llm_calls": sum(r["llm_calls"] for r in results),
        "total_tool_calls": sum(r["tool_calls"] for r in results),
        "avg_llm_calls_per_task": round(sum(r["llm_calls"] for r in results) / len(questions), 2),
        "avg_tool_calls_per_task": round(sum(r["tool_calls"] for r in results) / len(questions), 2),
    }
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[A1-ReAct] DONE. Total={total_time:.1f}s", flush=True)
    print(f"  LLM calls: {summary['total_llm_calls']}, Tool calls: {summary['total_tool_calls']}", flush=True)
    print(f"  Results -> {args.output}", flush=True)

if __name__ == "__main__":
    main()
