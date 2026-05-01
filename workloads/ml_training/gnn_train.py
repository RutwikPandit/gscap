"""
GNN Training Script -- E10 Experiment
GraphSAGE on ogbn-products with NeighborLoader mini-batch subgraph sampling.

This workload creates highly irregular CPU idle patterns because:
  - Each mini-batch samples a different subgraph (variable #edges, variable compute)
  - Scatter/gather message-passing ops have data-dependent latency
  - CPU-side neighbor sampling time depends on sampled node degrees (power-law dist.)
  - No periodicity: each batch is structurally unique

Expected idle pattern: very high CV in idle duration, no autocorrelation.
Compare vs. LLM training (low CV, high autocorrelation) for the "workload difficulty map."

Usage:
  python gnn_train.py [options]
  taskset -c 0-15 python gnn_train.py --num_workers 4   # socket-0 pinned

Arguments mirror llm_train.py where possible so the profiler orchestrator
can wrap both scripts with the same infrastructure.
"""

import argparse
import os
import time

import torch
import torch.nn.functional as F
from torch_geometric.datasets import FakeDataset
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator


DATASET_ROOT = "/proj/cpu-utilization-PG0/datasets"


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class GraphSAGE(torch.nn.Module):
    """3-layer GraphSAGE with mean aggregation."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 3, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, device, step_log_interval=10,
                    step_timestamps=None, max_steps=None):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_nodes = 0
    step_times = []

    for step, batch in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break

        t0 = time.perf_counter()

        batch = batch.to(device)
        optimizer.zero_grad()

        # Only train on the seed nodes (first batch_size nodes in NeighborLoader)
        out = model(batch.x, batch.edge_index)
        seed_out = out[:batch.batch_size]
        seed_labels = batch.y[:batch.batch_size].squeeze(1)

        loss = F.cross_entropy(seed_out, seed_labels)
        loss.backward()
        optimizer.step()

        # Record step boundary timestamp for correlation with idle events
        if step_timestamps is not None:
            step_timestamps.append(time.time())

        t1 = time.perf_counter()
        step_time = t1 - t0
        step_times.append(step_time)

        total_loss += float(loss) * batch.batch_size
        preds = seed_out.argmax(dim=-1)
        total_correct += int((preds == seed_labels).sum())
        total_nodes += batch.batch_size

        if (step + 1) % step_log_interval == 0:
            avg_step_time = sum(step_times[-step_log_interval:]) / step_log_interval
            print(
                f"  step {step+1:4d} | loss {loss.item():.4f} | "
                f"step_time {step_time*1000:.1f}ms | avg_step_time {avg_step_time*1000:.1f}ms | "
                f"nodes {total_nodes}"
            )

    avg_loss = total_loss / max(total_nodes, 1)
    accuracy = total_correct / max(total_nodes, 1)
    return avg_loss, accuracy, step_times


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_correct = 0
    total_nodes = 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index)
        preds = out[:batch.batch_size].argmax(dim=-1)
        labels = batch.y[:batch.batch_size].squeeze(1)
        total_correct += int((preds == labels).sum())
        total_nodes += batch.batch_size
    return total_correct / max(total_nodes, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _allowlist_pyg_globals():
    """Allowlist PyG data classes for torch.load weights_only=True (PyTorch 2.6+)."""
    try:
        from torch.serialization import add_safe_globals
        import torch_geometric.data.data as _data_mod
        import torch_geometric.data.storage as _storage_mod
        classes_to_allow = []
        for name in dir(_data_mod):
            obj = getattr(_data_mod, name)
            if isinstance(obj, type):
                classes_to_allow.append(obj)
        for name in dir(_storage_mod):
            obj = getattr(_storage_mod, name)
            if isinstance(obj, type):
                classes_to_allow.append(obj)
        add_safe_globals(classes_to_allow)
    except (ImportError, AttributeError):
        pass  # older PyTorch without add_safe_globals; no-op


def main():
    parser = argparse.ArgumentParser(description="GNN Training -- E10 (GraphSAGE on ogbn-products)")
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    parser.add_argument("--hidden_channels", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of GraphSAGE layers (= number of hop neighborhoods sampled)")
    parser.add_argument("--num_neighbors", type=str, default="15,10,5",
                        help="Comma-separated fan-out per layer, e.g. '15,10,5'")
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Number of seed nodes per mini-batch")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader worker processes for neighbor sampling")
    parser.add_argument("--prefetch", type=int, default=2,
                        help="DataLoader prefetch_factor")
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of full passes over the training split")
    parser.add_argument("--max_steps_per_epoch", type=int, default=None,
                        help="Cap steps per epoch (useful for quick profiling runs)")
    parser.add_argument("--eval_every", type=int, default=1,
                        help="Run validation every N epochs (0 = skip eval)")
    parser.add_argument("--log_interval", type=int, default=20,
                        help="Print step stats every N steps")
    parser.add_argument("--output_dir", type=str, default="./results/gnn_e10")
    parser.add_argument("--no_pin_memory", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Parse fan-out
    num_neighbors = [int(x) for x in args.num_neighbors.split(",")]
    assert len(num_neighbors) == args.num_layers, (
        f"--num_neighbors must have {args.num_layers} entries (one per layer)"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------
    # PyTorch 2.6 changed torch.load default to weights_only=True.
    # OGB datasets were pickled with PyG internal classes, so we must
    # allowlist them before loading.
    _allowlist_pyg_globals()

    print(f"\nLoading ogbn-products from {args.dataset_root} ...")
    dataset = PygNodePropPredDataset(name="ogbn-products", root=args.dataset_root)
    split_idx = dataset.get_idx_split()
    data = dataset[0]

    print(f"  Nodes: {data.num_nodes:,}")
    print(f"  Edges: {data.num_edges:,}")
    print(f"  Node features: {data.x.shape}")
    print(f"  Classes: {dataset.num_classes}")
    print(f"  Train nodes: {len(split_idx['train']):,}")
    print(f"  Val nodes:   {len(split_idx['valid']):,}")
    print(f"  Test nodes:  {len(split_idx['test']):,}")

    # ------------------------------------------------------------------
    # DataLoaders -- NeighborLoader creates variable-size subgraphs
    # Each mini-batch samples a different subgraph: the number of edges
    # depends on which seed nodes were selected and their neighborhood density.
    # This is the key source of per-batch variance in this workload.
    # ------------------------------------------------------------------
    pin_memory = not args.no_pin_memory and device.type == "cuda"

    train_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,   # fan-out per layer
        batch_size=args.batch_size,
        input_nodes=split_idx["train"],
        shuffle=True,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch if args.num_workers > 0 else None,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    val_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        batch_size=args.batch_size * 2,
        input_nodes=split_idx["valid"],
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        prefetch_factor=args.prefetch if args.num_workers > 0 else None,
        pin_memory=pin_memory,
        persistent_workers=min(args.num_workers, 2) > 0,
    )

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = GraphSAGE(
        in_channels=dataset.num_features,
        hidden_channels=args.hidden_channels,
        out_channels=dataset.num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: GraphSAGE ({args.num_layers} layers, {args.hidden_channels} hidden)")
    print(f"  Parameters: {total_params:,}")
    print(f"  Fan-out: {num_neighbors}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\nTraining for {args.epochs} epochs ...")
    print(f"  batch_size={args.batch_size}, num_workers={args.num_workers}, "
          f"prefetch={args.prefetch}, pin_memory={pin_memory}")

    all_step_times = []
    step_timestamps = []          # wall-clock timestamp at each step boundary
    epoch_results = []

    experiment_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_loss, train_acc, step_times = train_one_epoch(
            model, train_loader, optimizer, device,
            step_log_interval=args.log_interval,
            step_timestamps=step_timestamps,
            max_steps=args.max_steps_per_epoch,
        )

        epoch_wall = time.time() - epoch_start
        all_step_times.extend(step_times)

        val_acc = 0.0
        if args.eval_every > 0 and epoch % args.eval_every == 0:
            val_acc = evaluate(model, val_loader, device)

        import statistics
        if len(step_times) > 1:
            mean_t = statistics.mean(step_times) * 1000
            std_t = statistics.stdev(step_times) * 1000
            cv = std_t / mean_t if mean_t > 0 else 0.0
        else:
            mean_t, std_t, cv = 0.0, 0.0, 0.0

        print(f"  train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
              f"val_acc={val_acc:.4f}")
        print(f"  steps={len(step_times)} | epoch_wall={epoch_wall:.1f}s | "
              f"step_mean={mean_t:.1f}ms | step_std={std_t:.1f}ms | "
              f"step_CV={cv:.3f}")

        epoch_results.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "epoch_wall_s": epoch_wall,
            "step_mean_ms": mean_t,
            "step_std_ms": std_t,
            "step_cv": cv,
            "num_steps": len(step_times),
        })

    total_time = time.time() - experiment_start
    print(f"\nTotal training time: {total_time:.1f}s")

    # ------------------------------------------------------------------
    # Save step-time data for post-experiment analysis
    # (CV, autocorrelation, idle window correlation)
    # ------------------------------------------------------------------
    import json, statistics

    step_times_ms = [t * 1000 for t in all_step_times]
    if len(step_times_ms) > 1:
        overall_mean = statistics.mean(step_times_ms)
        overall_std = statistics.stdev(step_times_ms)
        overall_cv = overall_std / overall_mean if overall_mean > 0 else 0.0
    else:
        overall_mean = overall_std = overall_cv = 0.0

    summary = {
        "experiment": "E10",
        "workload": "GraphSAGE_ogbn-products",
        "args": vars(args),
        "total_time_s": total_time,
        "total_steps": len(all_step_times),
        "step_time_mean_ms": overall_mean,
        "step_time_std_ms": overall_std,
        "step_time_cv": overall_cv,
        "epochs": epoch_results,
    }

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")

    # Save raw step times for autocorrelation / histogram analysis
    step_times_path = os.path.join(args.output_dir, "step_times_ms.json")
    with open(step_times_path, "w") as f:
        json.dump(step_times_ms, f)
    print(f"Step times saved to {step_times_path}")

    timestamps_path = os.path.join(args.output_dir, "step_timestamps.json")
    with open(timestamps_path, "w") as f:
        json.dump(step_timestamps, f)
    print(f"Step timestamps saved to {timestamps_path}")

    print("\nDone.")
    print(f"Overall step CV={overall_cv:.3f} (high CV = irregular = governor stress)")


if __name__ == "__main__":
    main()
