"""Side-by-side OLD vs NEW comparison of validation + projection CSVs.

Run from repo root: python gscap_sim/outputs/_compare.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).parent

def read(p):
    if not Path(p).exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))

def fnum(s, default=0.0):
    try: return float(s)
    except (TypeError, ValueError): return default


def cmp_validation():
    old = read(ROOT / "validation/mape_table.OLD.csv")
    new = read(ROOT / "validation/mape_table.csv")
    print("=" * 110)
    print("VALIDATION (mape_table.csv)")
    print("=" * 110)
    hdr = ("{:<8} {:<14} {:<4} {:>8} {:>8} {:>9} {:>10} {:>10} {:>9}"
           .format("workload", "config", "ver", "rt_meas", "rt_pred",
                   "rt_mape%", "C6_meas", "C6_pred", "C6_mape%"))
    print(hdr)
    print("-" * 110)
    pairs = {}
    for r in old:
        pairs.setdefault((r["workload"], r["config"]), {})["OLD"] = r
    for r in new:
        pairs.setdefault((r["workload"], r["config"]), {})["NEW"] = r
    for key in sorted(pairs):
        for ver in ("OLD", "NEW"):
            r = pairs[key].get(ver)
            if not r:
                continue
            c6m_pct = fnum(r.get("c6_mape", "nan"), float("nan"))
            print("{:<8} {:<14} {:<4} {:>8.2f} {:>8.2f} {:>9.2f} {:>10.2e} {:>10.2e} {:>9}"
                  .format(r["workload"], r["config"], ver,
                          fnum(r["runtime_meas_s"]),
                          fnum(r["runtime_pred_s"]),
                          fnum(r["runtime_mape"]) * 100,
                          fnum(r["c6_meas_us"]),
                          fnum(r["c6_pred_us"]),
                          ("nan" if c6m_pct != c6m_pct else "%.1f" % (c6m_pct * 100))))
        print()


def cmp_projection(name):
    p_old = ROOT / f"projections/{name}.OLD.csv"
    p_new = ROOT / f"projections/{name}.csv"
    old = read(p_old); new = read(p_new)
    print("=" * 110)
    print(f"PROJECTION: {name}.csv")
    print("=" * 110)
    print("{:<8} {:<4} {:>8} {:>10} {:>10} {:>10} {:>10}"
          .format("workload", "ver", "runt%", "E_b_J", "E_p_J", "dE%", "pre_wk"))
    print("-" * 110)
    pairs = {}
    for r in old: pairs.setdefault(r["workload"], {})["OLD"] = r
    for r in new: pairs.setdefault(r["workload"], {})["NEW"] = r
    for w in sorted(pairs):
        for ver in ("OLD", "NEW"):
            r = pairs[w].get(ver)
            if not r:
                continue
            print("{:<8} {:<4} {:>+8.3f} {:>10.2f} {:>10.2f} {:>+10.2f} {:>10}"
                  .format(r["workload"], ver,
                          fnum(r["runtime_delta_pct"]),
                          fnum(r["energy_baseline_J"]),
                          fnum(r["energy_policy_J"]),
                          fnum(r["energy_delta_pct"]),
                          r.get("pre_wake_exits", "-")))
        print()


if __name__ == "__main__":
    cmp_validation()
    print()
    for n in ("gscap_vs_menu", "gscap_se_vs_menu"):
        cmp_projection(n)
        print()
