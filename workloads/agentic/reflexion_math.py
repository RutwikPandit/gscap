#!/usr/bin/env python3
"""
Workload A5: Reflexion agent on MATH problems.

The agent:
  1. Attempts to solve a math problem (LLM call)
  2. Evaluates its own answer (LLM call for reflection)
  3. If wrong or unsure, generates a reflection + new attempt
  4. Repeat up to max_trials times

This creates: progressive context growth, retry loops, KV-cache pressure,
and captures the reflection/self-correction overhead from Paper 1.

Requirements:
  pip install openai

Usage:
  python3 reflexion_math.py \
      --vllm_url http://localhost:8000 \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --num_tasks 10 \
      --max_trials 3 \
      --output traces/A5_run1
"""
import os, json, time, argparse, sys, re
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from openai import OpenAI
except ImportError:
    sys.exit("ERROR: pip install openai")

# ---------------------------------------------------------------------------
# Math problems (simple enough for small LLMs, still require reasoning)
# ---------------------------------------------------------------------------
MATH_PROBLEMS = [
    {"id":"M01","question":"What is 15% of 240?","answer":"36"},
    {"id":"M02","question":"If a train travels 120 miles in 2 hours, what is its speed in mph?","answer":"60"},
    {"id":"M03","question":"What is the area of a circle with radius 7? (use pi=3.14159, round to 2 decimal places)","answer":"153.94"},
    {"id":"M04","question":"Solve for x: 3x + 7 = 22","answer":"5"},
    {"id":"M05","question":"If you invest $1000 at 5% annual interest for 3 years (simple interest), how much interest do you earn?","answer":"150"},
    {"id":"M06","question":"What is the sum of the first 10 positive integers?","answer":"55"},
    {"id":"M07","question":"A rectangle has length 12 and width 8. What is its perimeter?","answer":"40"},
    {"id":"M08","question":"What is 7 factorial (7!)?","answer":"5040"},
    {"id":"M09","question":"If a store sells an item for $80 after applying a 20% discount, what was the original price?","answer":"100"},
    {"id":"M10","question":"What is the Pythagorean hypotenuse of a right triangle with legs 3 and 4?","answer":"5"},
    {"id":"M11","question":"How many ways can you arrange the letters in the word 'CAT'?","answer":"6"},
    {"id":"M12","question":"What is the mean of the numbers: 4, 8, 15, 16, 23, 42?","answer":"18"},
    {"id":"M13","question":"If x^2 = 144, what are the two values of x?","answer":"-12 and 12"},
    {"id":"M14","question":"A car gets 30 miles per gallon. How many gallons are needed to travel 450 miles?","answer":"15"},
    {"id":"M15","question":"What is the greatest common divisor (GCD) of 48 and 18?","answer":"6"},
]

SOLVE_SYSTEM = """You are a math expert. Solve the given math problem step by step, then state your final answer clearly.

Format:
Step 1: ...
Step 2: ...
...
Final Answer: <number or expression>"""

REFLECT_SYSTEM = """You are a math critic. Review the solution to a math problem.
If it is correct, respond with: CORRECT
If it is wrong, respond with: WRONG\nReflection: <explain what went wrong and how to fix it>

Be concise."""

def extract_final_answer(text: str) -> str:
    """Extract the Final Answer from LLM output."""
    m = re.search(r'[Ff]inal\s+[Aa]nswer[:\s]+(.+)', text)
    if m:
        return m.group(1).strip()
    # Fallback: last number
    nums = re.findall(r'-?\d+\.?\d*', text)
    return nums[-1] if nums else text[-50:].strip()

def is_correct(predicted: str, expected: str) -> bool:
    """Fuzzy numeric comparison."""
    pred_clean = predicted.strip().rstrip(".").lower()
    exp_clean  = expected.strip().rstrip(".").lower()
    if pred_clean == exp_clean:
        return True
    # Try numeric comparison
    try:
        p = float(pred_clean.split()[0].replace(",", ""))
        e = float(exp_clean.split()[0].replace(",", ""))
        return abs(p - e) < 0.01
    except Exception:
        return False

def run_reflexion_task(client, model, problem, max_trials, log, run_t0: float, task_idx: int):
    """Run one Reflexion task. Returns (final_answer, trials, llm_calls, correct)."""
    reflections = []
    llm_calls   = 0
    correct     = False
    final_answer = ""

    for trial in range(max_trials):
        # ---- Attempt ----
        reflection_context = ""
        if reflections:
            reflection_context = "\n\nPrevious attempts and reflections:\n" + \
                "\n".join(f"Trial {i+1}: {r}" for i, r in enumerate(reflections))

        user_msg = f"Problem: {problem['question']}{reflection_context}"
        t0 = time.time()
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SOLVE_SYSTEM},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=400,
                temperature=0.1,
            )
            solution = completion.choices[0].message.content
            llm_dur  = time.time() - t0
            in_tok   = completion.usage.prompt_tokens
            out_tok  = completion.usage.completion_tokens
        except Exception as e:
            llm_dur = time.time() - t0
            log.append({
                "type": "llm_error",
                "task_idx": task_idx,
                "trial": trial,
                "phase": "solve",
                "duration_s": round(llm_dur, 4),
                "ts_start_s": round(t0 - run_t0, 6),
                "ts_end_s": round((t0 + llm_dur) - run_t0, 6),
                "error": str(e),
            })
            break

        llm_calls += 1
        log.append({
            "type": "llm", "task_idx": task_idx, "trial": trial, "phase": "solve",
            "duration_s": round(llm_dur, 4),
            "ts_start_s": round(t0 - run_t0, 6),
            "ts_end_s": round((t0 + llm_dur) - run_t0, 6),
            "input_tokens": in_tok, "output_tokens": out_tok,
        })

        final_answer = extract_final_answer(solution)

        # Quick check against expected
        if is_correct(final_answer, problem["answer"]):
            correct = True
            break

        # ---- Reflection ----
        reflect_msg = (f"Problem: {problem['question']}\n\n"
                       f"Solution attempt:\n{solution}\n\n"
                       f"Expected answer: {problem['answer']}")
        t0 = time.time()
        try:
            r_completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": REFLECT_SYSTEM},
                    {"role": "user",   "content": reflect_msg},
                ],
                max_tokens=200,
                temperature=0.0,
            )
            reflection = r_completion.choices[0].message.content
            reflect_dur = time.time() - t0
            r_in_tok    = r_completion.usage.prompt_tokens
            r_out_tok   = r_completion.usage.completion_tokens
        except Exception as e:
            reflect_dur = time.time() - t0
            log.append({
                "type": "llm_error",
                "task_idx": task_idx,
                "trial": trial,
                "phase": "reflect",
                "duration_s": round(reflect_dur, 4),
                "ts_start_s": round(t0 - run_t0, 6),
                "ts_end_s": round((t0 + reflect_dur) - run_t0, 6),
                "error": str(e),
            })
            break

        llm_calls += 1
        log.append({
            "type": "llm", "task_idx": task_idx, "trial": trial, "phase": "reflect",
            "duration_s": round(reflect_dur, 4),
            "ts_start_s": round(t0 - run_t0, 6),
            "ts_end_s": round((t0 + reflect_dur) - run_t0, 6),
            "input_tokens": r_in_tok, "output_tokens": r_out_tok,
        })

        if "CORRECT" in reflection.upper():
            correct = True
            break

        # Extract reflection text for next trial
        reflect_text = re.sub(r'^WRONG\s*', '', reflection, flags=re.IGNORECASE).strip()
        reflections.append(reflect_text[:200])

    return final_answer, trial + 1, llm_calls, correct

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_url",   default="http://localhost:8000")
    p.add_argument("--model",      default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--num_tasks",  type=int, default=10)
    p.add_argument("--max_trials", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agent threads")
    p.add_argument("--output",     default="traces/A5")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    client = OpenAI(base_url=f"{args.vllm_url}/v1", api_key="dummy")

    problems = (MATH_PROBLEMS * ((args.num_tasks // len(MATH_PROBLEMS)) + 1))[:args.num_tasks]
    all_logs = []
    results  = []

    print(f"[A5-Reflexion] Running {len(problems)} tasks, max_trials={args.max_trials}, concurrency={args.concurrency}", flush=True)
    run_start = time.time()

    def process_task(i, prob):
        task_log = []
        t0 = time.time()
        answer, trials, llm_calls, correct = run_reflexion_task(
            client, args.model, prob, args.max_trials, task_log, run_start, i
        )
        duration = time.time() - t0
        result = {
            "task_id": prob["id"],
            "question": prob["question"],
            "expected": prob["answer"],
            "predicted": answer,
            "trials": trials,
            "llm_calls": llm_calls,
            "correct": correct,
            "duration_s": round(duration, 3),
        }
        return i, prob, result, task_log

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_task, i, p): i for i, p in enumerate(problems)}
        for future in as_completed(futures):
            i, prob, result, task_log = future.result()
            results.append(result)
            all_logs.extend(task_log)
            print(f"  Task {i+1}/{len(problems)}: {prob['question'][:55]}... -> {'CORRECT' if result['correct'] else 'WRONG'} in {result['trials']} trials, "
                  f"{result['llm_calls']} LLM calls, {result['duration_s']:.1f}s", flush=True)

    total_time = time.time() - run_start

    with open(os.path.join(args.output, "task_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.output, "event_log.jsonl"), "w") as f:
        for entry in all_logs:
            f.write(json.dumps(entry) + "\n")

    summary = {
        "workload": "A5_Reflexion_MATH",
        "num_tasks": len(problems),
        "total_duration_s": round(total_time, 3),
        "accuracy": round(sum(1 for r in results if r["correct"]) / len(results), 2),
        "avg_trials": round(sum(r["trials"] for r in results) / len(results), 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in results) / len(results), 2),
        "retry_rate": round(sum(1 for r in results if r["trials"] > 1) / len(results), 2),
    }
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[A5-Reflexion] DONE. Total={total_time:.1f}s  "
          f"acc={summary['accuracy']:.0%}  retry_rate={summary['retry_rate']:.0%}", flush=True)

if __name__ == "__main__":
    main()
