#!/usr/bin/env python3
"""
Workload A3: LangChain QA with web search + CPU summarization.

Pipeline: Query -> Web search (CPU/network) -> LexRank summarization (CPU) -> LLM answer (GPU)

This replicates Paper 2's LangChain workload where web search + summarization
dominate latency, and CPU energy scales to 44% of total at large batch.

Requirements:
  pip install openai requests beautifulsoup4 sumy nltk

Usage:
  python3 langchain_qa.py \
      --vllm_url http://localhost:8000 \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --num_queries 15 \
      --output traces/A3_run1
"""
import os, json, time, argparse, sys, re, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("ERROR: Run: pip install requests beautifulsoup4")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("ERROR: Run: pip install openai")

# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
QUESTIONS = [
    "What are the latest developments in quantum computing?",
    "How is artificial intelligence changing healthcare?",
    "What are the environmental impacts of electric vehicles?",
    "What is the current state of fusion energy research?",
    "How are large language models being used in scientific research?",
    "What are the main causes of the global chip shortage?",
    "What is the current state of self-driving car technology?",
    "How is machine learning being used in drug discovery?",
    "What are the security risks of AI systems?",
    "What is reinforcement learning from human feedback?",
    "How do transformers work in NLP?",
    "What is federated learning and why does it matter?",
    "What are the best practices for MLOps?",
    "How do diffusion models generate images?",
    "What is the difference between GPT-4 and previous GPT models?",
]

# ---------------------------------------------------------------------------
# Web search (DuckDuckGo HTML scrape — no API key needed)
# ---------------------------------------------------------------------------
def web_search(query: str, num_results: int = 3) -> list:
    """Perform a simple web search and return text snippets."""
    t0 = time.time()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; profiling-bot/1.0)"}
    try:
        url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
        resp = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        snippets = []
        for result in soup.select(".result__snippet")[:num_results]:
            text = result.get_text(strip=True)
            if text:
                snippets.append(text)
        duration = time.time() - t0
        return snippets, duration
    except Exception as e:
        duration = time.time() - t0
        return [f"Search failed: {e}"], duration

# ---------------------------------------------------------------------------
# CPU-based LexRank-style summarization (extractive)
# ---------------------------------------------------------------------------
def lexrank_summarize(texts: list, max_sentences: int = 3) -> str:
    """
    Simple extractive summarization: score sentences by word frequency.
    This is a CPU-intensive operation that creates idle periods for the GPU.
    """
    t0 = time.time()
    # Combine all texts
    full_text = " ".join(texts)

    # Tokenize sentences
    sentences = re.split(r'[.!?]+', full_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        return full_text[:300], time.time() - t0

    # Word frequency scoring
    words = re.findall(r'\b[a-z]+\b', full_text.lower())
    freq = {}
    for w in words:
        if len(w) > 3:  # skip short words
            freq[w] = freq.get(w, 0) + 1

    # Score sentences
    scores = []
    for sent in sentences:
        sent_words = re.findall(r'\b[a-z]+\b', sent.lower())
        score = sum(freq.get(w, 0) for w in sent_words) / max(len(sent_words), 1)
        scores.append((score, sent))

    # Take top sentences
    top = sorted(scores, reverse=True)[:max_sentences]
    summary = ". ".join(s for _, s in top[:max_sentences]) + "."
    duration = time.time() - t0
    return summary, duration

# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------
def llm_generate(client, model, question, summary, log, run_t0: float, task_idx: int):
    prompt = f"""Based on the following summary of web search results, answer the question concisely.

Summary: {summary[:600]}

Question: {question}
Answer:"""
    t0 = time.time()
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.0,
        )
        answer = completion.choices[0].message.content.strip()
        duration = time.time() - t0
        log.append({
            "type": "llm",
            "task_idx": task_idx,
            "duration_s": round(duration, 4),
            "ts_start_s": round(t0 - run_t0, 6),
            "ts_end_s": round((t0 + duration) - run_t0, 6),
            "input_tokens": completion.usage.prompt_tokens,
            "output_tokens": completion.usage.completion_tokens,
        })
        return answer, duration
    except Exception as e:
        duration = time.time() - t0
        log.append({
            "type": "llm_error",
            "task_idx": task_idx,
            "duration_s": round(duration, 4),
            "ts_start_s": round(t0 - run_t0, 6),
            "ts_end_s": round((t0 + duration) - run_t0, 6),
            "error": str(e),
        })
        return f"[error: {e}]", duration

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_url",    default="http://localhost:8000")
    p.add_argument("--model",       default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--num_queries", type=int, default=10)
    p.add_argument("--num_results", type=int, default=3)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agent threads")
    p.add_argument("--output",      default="traces/A3")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    client = OpenAI(base_url=f"{args.vllm_url}/v1", api_key="dummy")

    questions = (QUESTIONS * 5)[:args.num_queries]
    all_logs  = []
    results   = []

    print(f"[A3-LangChain] Running {len(questions)} queries, concurrency={args.concurrency}", flush=True)
    run_start = time.time()

    def process_query(i, question):
        task_log = []
        t0 = time.time()

        # Step 1: Web search (CPU + network)
        search_start = time.time()
        snippets, search_dur = web_search(question, args.num_results)
        search_end = time.time()
        task_log.append({
            "type": "tool", "task_idx": i, "tool": "web_search",
            "duration_s": round(search_dur, 4),
            "ts_start_s": round(search_start - run_start, 6),
            "ts_end_s": round(search_end - run_start, 6),
            "num_results": len(snippets),
        })

        # Step 2: Summarization (CPU-intensive)
        summarize_start = time.time()
        summary, summarize_dur = lexrank_summarize(snippets)
        summarize_end = time.time()
        task_log.append({
            "type": "tool", "task_idx": i, "tool": "lexrank_summarize",
            "duration_s": round(summarize_dur, 4),
            "ts_start_s": round(summarize_start - run_start, 6),
            "ts_end_s": round(summarize_end - run_start, 6),
            "input_chars": sum(len(s) for s in snippets),
            "output_chars": len(summary),
        })

        # Step 3: LLM generation (GPU)
        answer, gen_dur = llm_generate(client, args.model, question, summary, task_log, run_start, i)
        total_dur = time.time() - t0
        cpu_dur = search_dur + summarize_dur

        result = {
            "query": question,
            "answer": answer,
            "search_s": round(search_dur, 4),
            "summarize_s": round(summarize_dur, 4),
            "generation_s": round(gen_dur, 4),
            "total_s": round(total_dur, 4),
            "cpu_pct": round(100 * cpu_dur / max(total_dur, 1e-6), 1),
        }
        return i, result, task_log, cpu_dur

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_query, i, q): i for i, q in enumerate(questions)}
        for future in as_completed(futures):
            i, result, task_log, cpu_dur = future.result()
            results.append(result)
            all_logs.extend(task_log)
            print(f"  Query {i+1}/{len(questions)}: "
                  f"search={result['search_s']:.2f}s summ={result['summarize_s']:.3f}s gen={result['generation_s']:.2f}s "
                  f"(cpu={result['cpu_pct']:.0f}%)", flush=True)

    total_time = time.time() - run_start

    with open(os.path.join(args.output, "task_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.output, "event_log.jsonl"), "w") as f:
        for entry in all_logs:
            f.write(json.dumps(entry) + "\n")

    summary_out = {
        "workload": "A3_LangChain_QA",
        "num_queries": len(questions),
        "total_duration_s": round(total_time, 3),
        "avg_search_s": round(sum(r["search_s"] for r in results)/len(results), 4),
        "avg_summarize_s": round(sum(r["summarize_s"] for r in results)/len(results), 4),
        "avg_generation_s": round(sum(r["generation_s"] for r in results)/len(results), 4),
        "avg_cpu_pct": round(sum(r["cpu_pct"] for r in results)/len(results), 1),
    }
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary_out, f, indent=2)

    print(f"\n[A3-LangChain] DONE. Total={total_time:.1f}s", flush=True)
    print(f"  Avg CPU%={summary_out['avg_cpu_pct']:.0f}%  "
          f"(search={summary_out['avg_search_s']:.2f}s + summ={summary_out['avg_summarize_s']:.3f}s)", flush=True)

if __name__ == "__main__":
    main()
