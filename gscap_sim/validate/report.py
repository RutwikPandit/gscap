"""Generate validation figures from the MAPE table.

Two artifacts:
    predicted_vs_measured.png    3-panel scatter (runtime, C6 residency, RAPL)
                                 with diagonal reference. One marker per row.
    per_workload_breakdown.png   Grouped bar chart of MAPE per (workload,config)
                                 across the four C-state residency metrics + runtime.
                                 Red dashed line at 10% MAPE acceptance threshold.

Both regenerate from `mape_table.csv` written by validate/pipeline.py.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, List, Optional


def regenerate(out_dir: str) -> int:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    table = out_p / "mape_table.csv"
    if not table.exists():
        print(f"[validate.report] no {table}; run `validate` first")
        return 1
    rows = list(_iter_rows(table))
    _scatter(rows, out_p / "predicted_vs_measured.png")
    _bar(rows, out_p / "per_workload_breakdown.png")
    _residency_stack(rows, out_p / "residency_breakdown.png")
    return 0


def _iter_rows(path: Path):
    with open(path) as f:
        for r in csv.DictReader(f):
            yield r


def _safe_float(s: Optional[str]) -> Optional[float]:
    if s is None or s == "" or s == "nan":
        return None
    try:
        v = float(s)
        return v if not math.isnan(v) else None
    except ValueError:
        return None


def _scatter(rows: List[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[validate.report] matplotlib missing; skipping scatter")
        return

    panels = [
        ("Runtime (s)",     "runtime_meas_s", "runtime_pred_s",      1.0),
        ("C6 residency (s)", "c6_meas_us",    "c6_pred_us",          1e-6),
        ("RAPL (W)",        "rapl_meas_W",   None,                   1.0),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.2))
    for ax, (title, mk, pk, scale) in zip(axes, panels):
        xs, ys, labels = [], [], []
        for r in rows:
            mv = _safe_float(r.get(mk))
            pv = _safe_float(r.get(pk)) if pk else None
            if mv is None or pv is None:
                continue
            xs.append(mv * scale)
            ys.append(pv * scale)
            labels.append(f"{r['workload']}/{r['config']}")
        if not xs:
            ax.set_title(f"{title}\n(no data)")
            continue
        ax.scatter(xs, ys, alpha=0.7, s=60)
        lo, hi = min(xs + ys), max(xs + ys)
        rng = hi - lo if hi > lo else max(hi, 1.0)
        ax.plot([lo - 0.05 * rng, hi + 0.05 * rng],
                [lo - 0.05 * rng, hi + 0.05 * rng],
                "k--", lw=1, label="y = x")
        ax.set_xlabel("measured")
        ax.set_ylabel("simulator predicted")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("G-SCAP Simulator Validation", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[validate.report] wrote {path}")


def _residency_stack(rows: List[dict], path: Path) -> None:
    """Side-by-side stacked bars: measured vs predicted residency per state.

    Each (workload, config) gets two adjacent stacked bars. Stack segments are
    C1, C1E, C3, C6 with consistent colors so the eye can compare measured
    and predicted breakdowns at a glance.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[validate.report] matplotlib missing; skipping residency stack")
        return
    if not rows:
        return
    states = ["C1", "C1E", "C3", "C6"]
    colors = {"C1": "#9CA3AF", "C1E": "#60A5FA", "C3": "#34D399", "C6": "#F472B6"}
    labels = [f"{r['workload']}/{r['config']}" for r in rows]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 0.9), 4.4))
    bottom_meas = np.zeros(len(rows))
    bottom_pred = np.zeros(len(rows))
    for s in states:
        meas_key = f"{s.lower()}_meas_us"
        pred_key = f"{s.lower()}_pred_us"
        meas = np.array([(_safe_float(r.get(meas_key)) or 0) / 1e6 for r in rows])
        pred = np.array([(_safe_float(r.get(pred_key)) or 0) / 1e6 for r in rows])
        ax.bar(x - width / 2, meas, width, bottom=bottom_meas,
               color=colors[s], label=f"meas {s}", edgecolor="white",
               linewidth=0.4)
        ax.bar(x + width / 2, pred, width, bottom=bottom_pred,
               color=colors[s], hatch="///", alpha=0.85,
               edgecolor="white", linewidth=0.4)
        bottom_meas = bottom_meas + meas
        bottom_pred = bottom_pred + pred
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("aggregate residency (s)")
    ax.set_title("Per-state residency: measured (solid) vs simulator (hatched)")
    ax.grid(alpha=0.3, axis="y")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[s]) for s in states]
    ax.legend(handles, states, ncol=4, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[validate.report] wrote {path}")


def _bar(rows: List[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[validate.report] matplotlib missing; skipping bar")
        return

    metrics = [("runtime", "runtime_mape"),
               ("C6", "c6_mape"),
               ("C3", "c3_mape"),
               ("C1E", "c1e_mape")]
    labels = [f"{r['workload']}/{r['config']}" for r in rows]

    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 0.7), 4.2))
    width = 0.2
    x = np.arange(len(labels))
    for i, (mname, key) in enumerate(metrics):
        vals = [_safe_float(r.get(key)) for r in rows]
        # Replace None / nan with 0; cap visualization at 1.0 for readability.
        vals = [min(v, 1.0) if v is not None else 0.0 for v in vals]
        ax.bar(x + (i - len(metrics) / 2 + 0.5) * width, vals, width, label=mname)
    ax.axhline(0.10, color="r", lw=1, ls="--", label="10% gate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("MAPE (clipped at 1.0)")
    ax.set_title("Per (workload, config) MAPE breakdown")
    ax.set_ylim(0, 1.1)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="upper right", ncol=5, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[validate.report] wrote {path}")
