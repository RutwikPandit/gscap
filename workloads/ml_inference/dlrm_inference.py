#!/usr/bin/env python3
"""
DLRM-style inference workload using pure PyTorch.
Simulates embedding lookups + MLP, representative of recommendation model inference.
Runs at batch_size=1 to create sub-millisecond GPU kernel idle patterns.
"""
import torch, time, json, argparse, os, sys

class DLRMModel(torch.nn.Module):
    def __init__(self, num_tables=26, table_size=1000000, embedding_dim=128,
                 bottom_mlp_dims=None, top_mlp_dims=None):
        super().__init__()
        if bottom_mlp_dims is None:
            bottom_mlp_dims = [512, 256, 128]
        if top_mlp_dims is None:
            top_mlp_dims = [512, 256, 1]

        self.embeddings = torch.nn.ModuleList([
            torch.nn.EmbeddingBag(table_size, embedding_dim, mode='sum', sparse=True)
            for _ in range(num_tables)
        ])

        # Bottom MLP (dense features)
        dense_in = 13  # standard dense feature count
        layers = []
        in_d = dense_in
        for d in bottom_mlp_dims:
            layers += [torch.nn.Linear(in_d, d), torch.nn.ReLU()]
            in_d = d
        self.bottom_mlp = torch.nn.Sequential(*layers)

        # Top MLP
        top_in = embedding_dim * num_tables + bottom_mlp_dims[-1]
        layers = []
        in_d = top_in
        for i, d in enumerate(top_mlp_dims):
            layers.append(torch.nn.Linear(in_d, d))
            if i < len(top_mlp_dims) - 1:
                layers.append(torch.nn.ReLU())
            in_d = d
        self.top_mlp = torch.nn.Sequential(*layers)

    def forward(self, dense_x, sparse_indices):
        # dense bottom
        dense_out = self.bottom_mlp(dense_x)

        # sparse embedding lookups (main source of sub-ms GPU kernels)
        emb_outs = []
        for i, emb in enumerate(self.embeddings):
            idx = sparse_indices[i]
            out = emb(idx.unsqueeze(0))  # batch=1
            emb_outs.append(out)

        # concatenate
        cat = torch.cat([dense_out] + emb_outs, dim=1)
        return self.top_mlp(cat)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_queries", type=int, default=5000)
    p.add_argument("--num_tables", type=int, default=26)
    p.add_argument("--table_size", type=int, default=100000)
    p.add_argument("--embedding_dim", type=int, default=128)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--warmup", type=int, default=100)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DLRM] Using device: {device}", flush=True)

    model = DLRMModel(
        num_tables=args.num_tables,
        table_size=args.table_size,
        embedding_dim=args.embedding_dim
    ).to(device).eval()

    print(f"[DLRM] Model loaded. Warming up {args.warmup} queries...", flush=True)

    def make_inputs(bs):
        dense = torch.randn(bs, 13, device=device)
        sparse = [torch.randint(0, args.table_size, (bs,), device=device)
                  for _ in range(args.num_tables)]
        return dense, sparse

    with torch.no_grad():
        for _ in range(args.warmup):
            d, s = make_inputs(args.batch_size)
            _ = model(d, s)
        torch.cuda.synchronize()

    print(f"[DLRM] Warmup done. Running {args.num_queries} inference queries...", flush=True)

    latencies_ms = []
    t_total_start = time.perf_counter()

    with torch.no_grad():
        for i in range(args.num_queries):
            d, s = make_inputs(args.batch_size)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(d, s)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000)
            if i % 500 == 0:
                print(f"[DLRM] Query {i}/{args.num_queries}", flush=True)

    total_s = time.perf_counter() - t_total_start
    lats = sorted(latencies_ms)
    n = len(lats)

    summary = {
        "batch_size": args.batch_size,
        "num_queries": args.num_queries,
        "num_tables": args.num_tables,
        "table_size": args.table_size,
        "embedding_dim": args.embedding_dim,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "total_time_s": round(total_s, 3),
        "throughput_qps": round(args.num_queries / total_s, 2),
        "latency_mean_ms": round(sum(lats)/n, 4),
        "latency_p50_ms":  round(lats[int(n*0.50)], 4),
        "latency_p90_ms":  round(lats[int(n*0.90)], 4),
        "latency_p99_ms":  round(lats[int(n*0.99)], 4),
        "latency_min_ms":  round(lats[0], 4),
        "latency_max_ms":  round(lats[-1], 4),
    }

    out_path = os.path.join(args.output_dir, "dlrm_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[DLRM] Done. Mean latency={summary['latency_mean_ms']:.3f}ms  P99={summary['latency_p99_ms']:.3f}ms", flush=True)
    print(f"[DLRM] Throughput={summary['throughput_qps']:.1f} QPS  Total={summary['total_time_s']:.1f}s", flush=True)
    print(f"[DLRM] Summary -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
