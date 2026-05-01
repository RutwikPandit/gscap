#!/usr/bin/env python3
"""
Workload A2: RAG Pipeline (Haystack-style) using FAISS for CPU-heavy retrieval.

Pipeline: Query -> FAISS vector search (CPU) -> LLM generation (GPU)

This workload is CPU-dominated: retrieval takes 84-91% of latency per Paper 2.
We use a local FAISS index over Wikipedia passages or a synthetic corpus.

Requirements:
  pip install faiss-cpu sentence-transformers openai numpy

Usage:
  python3 rag_pipeline.py \
      --vllm_url http://localhost:8000 \
      --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
      --num_queries 30 \
      --corpus_size 50000 \
      --output traces/A2_run1
"""
import os, json, time, argparse, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import faiss
except ImportError:
    sys.exit("ERROR: faiss-cpu not found. Run: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    sys.exit("ERROR: sentence-transformers not found. Run: pip install sentence-transformers")

try:
    from openai import OpenAI
except ImportError:
    sys.exit("ERROR: openai not found. Run: pip install openai")

# ---------------------------------------------------------------------------
# Sample QA questions for RAG
# ---------------------------------------------------------------------------
QA_QUESTIONS = [
    "What is machine learning?",
    "How does the internet work?",
    "What causes climate change?",
    "What is quantum computing?",
    "How do vaccines work?",
    "What is artificial intelligence?",
    "How does a computer processor work?",
    "What is the greenhouse effect?",
    "What is DNA and how does it work?",
    "How do neural networks learn?",
    "What is blockchain technology?",
    "How does GPS work?",
    "What is the difference between RAM and storage?",
    "How does encryption work?",
    "What is photosynthesis?",
    "How do electric vehicles work?",
    "What causes earthquakes?",
    "What is the ozone layer?",
    "How does the human immune system work?",
    "What is dark matter?",
    "How do solar panels generate electricity?",
    "What is CRISPR gene editing?",
    "How does 5G wireless work?",
    "What causes inflation?",
    "How does natural language processing work?",
    "What is reinforcement learning?",
    "How do rockets work?",
    "What is the big bang theory?",
    "How does WiFi work?",
    "What is deep learning?",
]

def build_synthetic_corpus(size: int, embed_dim: int = 384):
    """
    Build a synthetic corpus of text passages + embeddings.
    In production you'd load real Wikipedia passages.
    """
    print(f"[A2-RAG] Building synthetic corpus of {size} passages...", flush=True)
    np.random.seed(42)
    # Random unit vectors simulating embeddings
    embeddings = np.random.randn(size, embed_dim).astype("float32")
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= norms
    # Synthetic passage texts
    passages = [f"Passage {i}: This is a synthetic document about topic {i % 100}." for i in range(size)]
    return embeddings, passages

def build_faiss_index(embeddings: np.ndarray):
    """Build a FAISS flat IP index (exact search)."""
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # Inner product = cosine after normalization
    index.add(embeddings)
    print(f"[A2-RAG] FAISS index built: {index.ntotal} vectors, dim={d}", flush=True)
    return index

def retrieve(index, passages, query_embedding: np.ndarray, top_k: int = 5):
    """CPU-heavy retrieval step."""
    t0 = time.time()
    D, I = index.search(query_embedding.reshape(1, -1), top_k)
    duration = time.time() - t0
    retrieved = [passages[i] for i in I[0] if i >= 0]
    return retrieved, duration

def generate_answer(client, model, question, context_passages, log, run_t0: float, task_idx: int):
    """LLM generation step (GPU)."""
    context = "\n".join(f"- {p}" for p in context_passages[:3])
    prompt = f"""Use the following context to answer the question concisely.

Context:
{context}

Question: {question}
Answer:"""
    t0 = time.time()
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=128,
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vllm_url",    default="http://localhost:8000")
    p.add_argument("--model",       default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--num_queries", type=int, default=20)
    p.add_argument("--corpus_size", type=int, default=50000,
                   help="Number of passages in FAISS index (larger = more CPU time)")
    p.add_argument("--top_k",       type=int, default=5)
    p.add_argument("--embed_dim",   type=int, default=384)
    p.add_argument("--concurrency", type=int, default=1, help="Number of concurrent agent threads")
    p.add_argument("--output",      default="traces/A2")
    p.add_argument("--use_embedder", action="store_true",
                   help="Use real SentenceTransformer (slower setup, real embeddings)")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)
    client = OpenAI(base_url=f"{args.vllm_url}/v1", api_key="dummy")

    # Build corpus
    embeddings, passages = build_synthetic_corpus(args.corpus_size, args.embed_dim)
    index = build_faiss_index(embeddings)

    # Optionally load a real embedder for query encoding
    if args.use_embedder:
        print("[A2-RAG] Loading sentence embedder...", flush=True)
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
    else:
        embedder = None

    questions = (QA_QUESTIONS * 10)[:args.num_queries]
    all_logs  = []
    results   = []

    print(f"[A2-RAG] Running {len(questions)} queries, corpus_size={args.corpus_size}, concurrency={args.concurrency}", flush=True)
    run_start = time.time()

    def process_query(i, question):
        task_log = []
        t0 = time.time()

        # Query embedding (CPU)
        if embedder:
            qe = embedder.encode([question])[0].astype("float32")
            norm = np.linalg.norm(qe)
            if norm > 0:
                qe /= norm
        else:
            np.random.seed(i)
            qe = np.random.randn(args.embed_dim).astype("float32")
            qe /= np.linalg.norm(qe)

        # Retrieval (CPU-heavy)
        retrieval_start = time.time()
        retrieved, retrieval_dur = retrieve(index, passages, qe, args.top_k)
        retrieval_end = time.time()
        task_log.append({
            "type": "tool",
            "task_idx": i,
            "tool": "faiss_retrieval",
            "duration_s": round(retrieval_dur, 4),
            "ts_start_s": round(retrieval_start - run_start, 6),
            "ts_end_s": round(retrieval_end - run_start, 6),
            "top_k": args.top_k,
            "corpus_size": args.corpus_size,
        })

        # Generation (GPU)
        answer, gen_dur = generate_answer(client, args.model, question, retrieved, task_log, run_start, i)
        total_dur = time.time() - t0

        result = {
            "query": question,
            "answer": answer,
            "retrieval_s": round(retrieval_dur, 4),
            "generation_s": round(gen_dur, 4),
            "total_s": round(total_dur, 4),
            "retrieval_pct": round(100 * retrieval_dur / max(total_dur, 1e-6), 1),
        }
        return i, result, task_log

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(process_query, i, q): i for i, q in enumerate(questions)}
        for future in as_completed(futures):
            i, result, task_log = future.result()
            results.append(result)
            all_logs.extend(task_log)
            print(f"  Query {i+1}/{len(questions)}: retrieval={result['retrieval_s']:.3f}s gen={result['generation_s']:.3f}s "
                  f"(retrieval={result['retrieval_pct']:.0f}%)", flush=True)

    total_time = time.time() - run_start

    with open(os.path.join(args.output, "task_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.output, "event_log.jsonl"), "w") as f:
        for entry in all_logs:
            f.write(json.dumps(entry) + "\n")

    retrieval_times = [r["retrieval_s"] for r in results]
    gen_times       = [r["generation_s"] for r in results]
    summary = {
        "workload": "A2_RAG_Pipeline",
        "num_queries": len(questions),
        "corpus_size": args.corpus_size,
        "total_duration_s": round(total_time, 3),
        "avg_retrieval_s": round(sum(retrieval_times)/len(retrieval_times), 4),
        "avg_generation_s": round(sum(gen_times)/len(gen_times), 4),
        "avg_retrieval_pct": round(sum(r["retrieval_pct"] for r in results)/len(results), 1),
    }
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[A2-RAG] DONE. Total={total_time:.1f}s", flush=True)
    print(f"  Avg retrieval={summary['avg_retrieval_s']:.3f}s ({summary['avg_retrieval_pct']:.0f}% of latency)", flush=True)

if __name__ == "__main__":
    main()
