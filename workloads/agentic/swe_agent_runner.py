#!/usr/bin/env python3
"""
Workload A4: SWE-Agent-style coding agent.

The agent receives a programming task and iteratively:
  1. Calls LLM to write/fix code (GPU)
  2. Executes code in a subprocess (CPU) — captures stdout/stderr
  3. Feeds execution output back as observation
  4. Repeats until: code passes, max_steps reached, or agent declares done

This creates:
  - Bursty memory spikes from subprocess execution (Paper 3 pattern)
  - CPU activity during code exec while GPU is idle
  - Unpredictable step counts per task

Requirements:
  pip install openai

Usage:
  python3 swe_agent_runner.py \
      --vllm_url http://localhost:8000 \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --num_tasks 10 \
      --output traces/A4_run1
"""
import os, json, time, argparse, sys, re, tempfile, subprocess, textwrap
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from openai import OpenAI
except ImportError:
    sys.exit("ERROR: pip install openai")

# ---------------------------------------------------------------------------
# Programming tasks
# ---------------------------------------------------------------------------
CODING_TASKS = [
    {
        "id": "T01",
        "description": "Write a Python function that returns the nth Fibonacci number using memoization.",
        "test_code": "assert fib(0)==0; assert fib(1)==1; assert fib(10)==55; print('PASSED')",
    },
    {
        "id": "T02",
        "description": "Write a Python function to check if a string is a palindrome (case-insensitive, ignoring spaces).",
        "test_code": "assert is_palindrome('racecar'); assert is_palindrome('A man a plan a canal Panama'); assert not is_palindrome('hello'); print('PASSED')",
    },
    {
        "id": "T03",
        "description": "Write a Python function that performs binary search on a sorted list. Return the index or -1.",
        "test_code": "assert binary_search([1,3,5,7,9], 5)==2; assert binary_search([1,3,5,7,9], 6)==-1; print('PASSED')",
    },
    {
        "id": "T04",
        "description": "Write a Python class implementing a stack with push, pop, peek, and is_empty methods.",
        "test_code": "s=Stack(); s.push(1); s.push(2); assert s.peek()==2; assert s.pop()==2; assert not s.is_empty(); print('PASSED')",
    },
    {
        "id": "T05",
        "description": "Write a Python function to flatten a nested list of arbitrary depth.",
        "test_code": "assert flatten([1,[2,[3,[4]],5]])==[1,2,3,4,5]; assert flatten([1,2,3])==[1,2,3]; print('PASSED')",
    },
    {
        "id": "T06",
        "description": "Write a Python function that counts word frequencies in a string, returning a sorted list of (word, count) tuples.",
        "test_code": "r=word_freq('the cat sat on the mat'); assert r[0][0]=='the' and r[0][1]==2; print('PASSED')",
    },
    {
        "id": "T07",
        "description": "Write a Python function to merge two sorted lists into one sorted list without using sort().",
        "test_code": "assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]; assert merge_sorted([],[1,2])==[1,2]; print('PASSED')",
    },
    {
        "id": "T08",
        "description": "Write a Python function to find all prime numbers up to n using the Sieve of Eratosthenes.",
        "test_code": "assert sieve(10)==[2,3,5,7]; assert sieve(2)==[2]; assert sieve(1)==[]; print('PASSED')",
    },
    {
        "id": "T09",
        "description": "Write a Python function to rotate a list by k positions to the right.",
        "test_code": "assert rotate([1,2,3,4,5], 2)==[4,5,1,2,3]; assert rotate([1,2,3], 0)==[1,2,3]; print('PASSED')",
    },
    {
        "id": "T10",
        "description": "Write a Python function to find the longest common subsequence (LCS) of two strings.",
        "test_code": "assert lcs('abcde','ace')=='ace'; assert lcs('abc','abc')=='abc'; assert lcs('abc','def')==''; print('PASSED')",
    },
]

SYSTEM_PROMPT = """You are a coding agent. You will be given a programming task.
Write Python code to solve it, then I will execute it and show you the output.
Iterate until the tests pass.

Reply with ONLY a Python code block, like:
```python
<your code here>
```

Do not explain. Do not add prose. Just the code block."""

def extract_code(text: str) -> str:
    """Extract Python code from markdown code block."""
    m = re.search(r'```python\s*(.*?)```', text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: try bare code block
    m2 = re.search(r'```\s*(.*?)```', text, re.DOTALL)
    if m2:
        return m2.group(1).strip()
    # Last resort: return raw text
    return text.strip()

def execute_code(code: str, test_code: str, timeout: int = 10) -> tuple:
    """Execute code + tests in a subprocess. Returns (stdout, stderr, returncode, duration_s)."""
    full_code = code + "\n\n# Tests\n" + test_code
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        fname = f.name

    t0 = time.time()
    try:
        result = subprocess.run(
            [sys.executable, fname],
            capture_output=True, text=True, timeout=timeout
        )
        duration = time.time() - t0
        os.unlink(fname)
        return result.stdout[:500], result.stderr[:500], result.returncode, duration
    except subprocess.TimeoutExpired:
        duration = time.time() - t0
        try:
            os.unlink(fname)
        except Exception:
            pass
        return "", "TIMEOUT", -1, duration
    except Exception as e:
        duration = time.time() - t0
        try:
            os.unlink(fname)
        except Exception:
            pass
        return "", str(e), -1, duration

def run_coding_task(client, model, task, max_steps, log, run_t0: float, task_idx: int):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Task: {task['description']}\n\nWrite code that passes: {task['test_code']}"},
    ]
    llm_calls = 0
    tool_calls = 0

    for step in range(max_steps):
        # LLM step
        t0 = time.time()
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=512,
                temperature=0.1,
            )
            llm_text = completion.choices[0].message.content
            llm_dur = time.time() - t0
            in_tok = completion.usage.prompt_tokens
            out_tok = completion.usage.completion_tokens
        except Exception as e:
            llm_dur = time.time() - t0
            log.append({
                "type": "llm_error",
                "task_idx": task_idx,
                "step": step,
                "duration_s": round(llm_dur, 4),
                "ts_start_s": round(t0 - run_t0, 6),
                "ts_end_s": round((t0 + llm_dur) - run_t0, 6),
                "error": str(e),
            })
            break

        llm_calls += 1
        log.append({
            "type": "llm", "task_idx": task_idx, "step": step,
            "duration_s": round(llm_dur, 4),
            "ts_start_s": round(t0 - run_t0, 6),
            "ts_end_s": round((t0 + llm_dur) - run_t0, 6),
            "input_tokens": in_tok, "output_tokens": out_tok,
        })
        messages.append({"role": "assistant", "content": llm_text})

        # Extract and execute code (CPU subprocess)
        code = extract_code(llm_text)
        exec_start = time.time()
        stdout, stderr, rc, exec_dur = execute_code(code, task["test_code"])
        exec_end = time.time()
        tool_calls += 1
        log.append({
            "type": "tool", "task_idx": task_idx, "step": step,
            "tool": "python_exec",
            "duration_s": round(exec_dur, 4),
            "ts_start_s": round(exec_start - run_t0, 6),
            "ts_end_s": round(exec_end - run_t0, 6),
            "returncode": rc,
            "stdout_len": len(stdout),
            "stderr_len": len(stderr),
        })

        if rc == 0 and "PASSED" in stdout:
            return "PASSED", step + 1, llm_calls, tool_calls

        # Feed error back
        obs = f"Execution result (rc={rc}):\nSTDOUT: {stdout}\nSTDERR: {stderr}\n\nFix the code."
        messages.append({"role": "user", "content": obs})

    return "FAILED", max_steps, llm_calls, tool_calls

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_url",   default="http://localhost:8000")
    p.add_argument("--model",      default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--num_tasks",  type=int, default=5)
    p.add_argument("--max_steps",  type=int, default=5)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agent threads")
    p.add_argument("--output",     default="traces/A4")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    client = OpenAI(base_url=f"{args.vllm_url}/v1", api_key="dummy")

    tasks = (CODING_TASKS * ((args.num_tasks // len(CODING_TASKS)) + 1))[:args.num_tasks]
    all_logs = []
    results  = []

    print(f"[A4-SWEAgent] Running {len(tasks)} coding tasks, max_steps={args.max_steps}, concurrency={args.concurrency}", flush=True)
    run_start = time.time()

    def process_task(i, task):
        task_log = []
        t0 = time.time()
        status, steps, llm_calls, tool_calls = run_coding_task(
            client, args.model, task, args.max_steps, task_log, run_start, i
        )
        duration = time.time() - t0
        result = {
            "task_id": task["id"],
            "status": status,
            "steps": steps,
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "duration_s": round(duration, 3),
        }
        return i, task, result, task_log

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_task, i, t): i for i, t in enumerate(tasks)}
        for future in as_completed(futures):
            i, task, result, task_log = future.result()
            results.append(result)
            all_logs.extend(task_log)
            print(f"  Task {i+1}/{len(tasks)}: {task['description'][:60]}... -> {result['status']} in {result['steps']} steps, {result['duration_s']:.1f}s", flush=True)

    total_time = time.time() - run_start

    with open(os.path.join(args.output, "task_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.output, "event_log.jsonl"), "w") as f:
        for entry in all_logs:
            f.write(json.dumps(entry) + "\n")

    summary = {
        "workload": "A4_SWEAgent_Coding",
        "num_tasks": len(tasks),
        "total_duration_s": round(total_time, 3),
        "pass_rate": round(sum(1 for r in results if r["status"] == "PASSED") / len(results), 2),
        "avg_steps": round(sum(r["steps"] for r in results) / len(results), 2),
        "avg_llm_calls": round(sum(r["llm_calls"] for r in results) / len(results), 2),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in results) / len(results), 2),
    }
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[A4-SWEAgent] DONE. Total={total_time:.1f}s  pass_rate={summary['pass_rate']:.0%}", flush=True)

if __name__ == "__main__":
    main()
