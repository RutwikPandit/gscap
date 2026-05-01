"""Regenerate per-sweep PNGs from the CSVs in `out_dir`.

Each `sweep_<name>.csv` produces `sweep_<name>.png`. We re-infer the schema:

    predictor_accuracy.csv -> x = noise_us
    mam_size.csv           -> x = mam_size
    hw_latency.csv         -> x = exit_latency_scale
    cost_model_sensitivity -> x = alpha_factor

All have a `workload` group key and `improvement_pct` y.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple


_SCHEMA = {
    "sweep_predictor_accuracy.csv":
        ("noise_us",          "EMA noise (us)",                    "Predictor accuracy sweep"),
    "sweep_mam_size.csv":
        ("mam_size",          "MAM ring buffer size N",            "MAM size sweep"),
    "sweep_hw_latency.csv":
        ("exit_latency_scale", "C-state exit latency scale",       "Future-HW latency sweep"),
    "sweep_cost_model_sensitivity.csv":
        ("alpha_factor",      "alpha scale factor",                "Cost-model sensitivity"),
}


def regenerate(out_dir: str) -> int:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    found = 0
    for fn, (xkey, xlabel, title) in _SCHEMA.items():
        csvp = p / fn
        if not csvp.exists():
            continue
        rows = list(_read(csvp))
        png = p / fn.replace(".csv", ".png")
        _line_chart(rows, xkey, xlabel, title, png)
        found += 1
    if not found:
        print(f"[sweep.report] no sweep CSVs in {p}")
    return 0


def _read(path: Path):
    with open(path) as f:
        for row in csv.DictReader(f):
            yield row


def _line_chart(rows: List[dict], xkey: str, xlabel: str,
                title: str, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[sweep.report] matplotlib missing; skipping {path}")
        return
    series: Dict[str, List[Tuple[float, float]]] = {}
    for r in rows:
        try:
            x = float(r[xkey])
            y = float(r["improvement_pct"])
        except (KeyError, ValueError):
            continue
        series.setdefault(r["workload"], []).append((x, y))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, pts in series.items():
        pts.sort()
        xs = [a for a, _ in pts]
        ys = [b for _, b in pts]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("G-SCAP runtime improvement (%)")
    ax.set_title(title)
    ax.axhline(0, color="k", lw=0.5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[sweep.report] wrote {path}")
