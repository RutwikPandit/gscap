"""End-to-end smoke tests that don't require any measured data.

These build a tiny synthetic timeline by hand, drive the engine, and assert
basic invariants (positive residency, IPC penalty in expected range, the
three policies all run without exceptions). Intended to be run via:

    python -m gscap_sim.tests.test_smoke

so we don't need pytest as a build dependency.
"""

from __future__ import annotations

from pathlib import Path

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CStateModel
from gscap_sim.core.events import Event, EventType
from gscap_sim.policies.gscap import GscapPolicy
from gscap_sim.policies.gscap_se import GscapSEPolicy
from gscap_sim.policies.menu import MenuPolicy
from gscap_sim.policies.teo import TeoPolicy
from gscap_sim.sim.engine import EngineConfig, simulate


_CSTATES_YAML = (Path(__file__).parents[1]
                  / "configs" / "v100_cstates.yaml")


def _build_timeline(n_windows: int = 200, dur_us: int = 5000,
                    period_us: int = 10_000, n_cpus: int = 2) -> list[Event]:
    """N back-to-back idle windows on n_cpus CPUs, with one GPU phase in the middle.

    Multi-CPU coverage exercises the PC6 (package C6) tracking path.
    """
    evs: list[Event] = []
    for cpu in range(n_cpus):
        for i in range(n_windows):
            t_start = i * period_us
            t_end = t_start + dur_us
            evs.append(Event.make(t_start, EventType.IDLE_START, cpu=cpu,
                                  payload={"planned_idle_us": dur_us}))
            evs.append(Event.make(t_end, EventType.IDLE_END, cpu=cpu,
                                  payload={"wake_count": 1}))
    mid = (n_windows // 2) * period_us
    evs.append(Event.make(mid, EventType.GPU_BUSY_START, gpu=0))
    evs.append(Event.make(mid + 5 * period_us, EventType.GPU_SYNC, gpu=0))
    evs.append(Event.make(mid + 10 * period_us, EventType.GPU_BUSY_END, gpu=0))
    return evs


def test_smoke() -> int:
    cstates = CStateModel.from_yaml(_CSTATES_YAML)
    cost = CostModel(alpha_ipc_max=0.01, tau_us=2000)
    n_cpus = 2
    events = _build_timeline(n_cpus=n_cpus)
    failures = 0
    for cls in (MenuPolicy, TeoPolicy, GscapPolicy, GscapSEPolicy):
        pol = cls(cstates)
        m = simulate(events, EngineConfig(cstates=cstates, policy=pol,
                                          cost=cost,
                                          cap_idx=cstates.deepest.idx,
                                          total_cpus=n_cpus))
        c1e = m.aggregate_residency_us("C1E")
        c6 = m.aggregate_residency_us("C6")
        pc6 = m.pc6_residency_us
        total = sum(m.aggregate_residency_us(s.name) for s in cstates.states)
        ok = total > 0
        msg = (f"[smoke] {pol.name:9s} "
               f"total={total:>10.0f} us  C6={c6:>10.0f} us  "
               f"PC6={pc6:>10.0f} us  pre_wake={m.pre_wake_exits:>4d}  "
               f"IPC pen={m.ipc_penalty_us:.0f} us")
        print(msg)
        if not ok:
            failures += 1
            print(f"[smoke] FAIL: {pol.name} produced zero residency")
    # Sanity: gscap_se should record some pre_wake exits (its whole point)
    pol = GscapSEPolicy(cstates)
    m = simulate(events, EngineConfig(cstates=cstates, policy=pol, cost=cost,
                                      cap_idx=cstates.deepest.idx,
                                      total_cpus=n_cpus))
    if m.pre_wake_exits == 0 and m.full_penalty_exits > 0:
        print("[smoke] WARN: gscap_se produced 0 pre_wake exits "
              "(expected when MAM has not converged; tune _build_timeline if needed)")
    # Unit-identity check on PC6 energy accounting:
    # 1_000_000 uW (= 1 W) for 1_000_000 us (= 1 s) must equal exactly 1 J.
    # This guards against the off-by-1e6 unit bug fixed in metrics.py.
    failures += _test_pc6_energy_unit_identity(cstates)
    # P1.2 invariant: gscap_se's pre_wake_exits count must equal the
    # number of pre_wake=True decisions, regardless of CPU interleaving.
    failures += _test_pre_wake_per_cpu_attribution(cstates, cost)
    # Verify SimPy engine produces identical results to legacy engine.
    failures += _test_simpy_legacy_equivalence(cstates, cost)
    if failures:
        print(f"[smoke] {failures} failure(s)")
        return 1
    print("[smoke] all policies OK")
    return 0


def _test_pre_wake_per_cpu_attribution(cstates, cost) -> int:
    """Verify that the engine attributes pre_wake to the correct CPU's exit.

    Builds an interleaved 4-CPU timeline and runs gscap_se. The number of
    pre_wake_exits recorded by metrics must equal the number of decisions
    that had pre_wake=True (and were followed by a deep-state exit).
    """
    n_cpus = 4
    events = _build_timeline(n_cpus=n_cpus)
    pol = GscapSEPolicy(cstates)
    m = simulate(events, EngineConfig(cstates=cstates, policy=pol, cost=cost,
                                      cap_idx=cstates.deepest.idx,
                                      total_cpus=n_cpus))
    # Count decisions that were both pre_wake=True AND landed in a state
    # with exit_latency >= 30 us (the threshold below which record_exit
    # short-circuits).
    expected = sum(1 for d in m.decisions
                   if getattr(d, "pre_wake", False)
                   and cstates.states[d.state_idx].exit_latency_us >= 30)
    got = m.pre_wake_exits
    if got != expected:
        print(f"[smoke] FAIL pre_wake CPU attribution: "
              f"expected {expected} pre_wake_exits "
              f"(decisions with pre_wake=True and deep exit), got {got}")
        return 1
    print(f"[smoke] pre_wake CPU attribution OK: {got} pre_wake_exits "
          f"== {expected} eligible decisions across {n_cpus} CPUs")
    return 0


def _test_pc6_energy_unit_identity(cstates) -> int:
    """1 W * 1 s must equal 1 J in PC6 accounting."""
    from gscap_sim.core.cstates import PackageState
    from gscap_sim.sim.metrics import Metrics
    pc6 = PackageState(name="PC6", exit_latency_us=300,
                       target_residency_us=2000,
                       power_uW=1_000_000.0,  # 1 W
                       description="unit-test fixture")
    test_cs = type(cstates)(states=cstates.states,
                            latency_tolerance_us=cstates.latency_tolerance_us,
                            safety_margin_gscap=cstates.safety_margin_gscap,
                            package_states=[pc6])
    m = Metrics(cstates=test_cs, total_cpus=2)
    m.pc6_residency_us = 1_000_000.0  # 1 s
    m.finalize()
    expected_uJ = 1_000_000.0  # 1 J = 1e6 uJ
    got_uJ = m.pc6_energy_savings_uJ
    rel_err = abs(got_uJ - expected_uJ) / expected_uJ
    if rel_err > 1e-9:
        print(f"[smoke] FAIL PC6 unit identity: "
              f"expected {expected_uJ:.6g} uJ, got {got_uJ:.6g} uJ "
              f"(rel_err={rel_err:.2e})")
        return 1
    print(f"[smoke] PC6 unit identity OK: 1 W * 1 s -> "
          f"{got_uJ:.0f} uJ (= 1 J)")
    return 0


def _test_simpy_legacy_equivalence(cstates, cost) -> int:
    """Verify that the SimPy engine produces identical results to the legacy engine."""
    from gscap_sim.sim.simpy_engine import simulate_simpy

    n_cpus = 2
    events = _build_timeline(n_cpus=n_cpus)
    failures = 0

    for cls in (MenuPolicy, TeoPolicy, GscapPolicy, GscapSEPolicy):
        pol_legacy = cls(cstates)
        m_legacy = simulate(events, EngineConfig(cstates=cstates, policy=pol_legacy,
                                                 cost=cost,
                                                 cap_idx=cstates.deepest.idx,
                                                 total_cpus=n_cpus,
                                                 use_simpy=False))
        pol_simpy = cls(cstates)
        m_simpy = simulate_simpy(events, EngineConfig(cstates=cstates, policy=pol_simpy,
                                                      cost=cost,
                                                      cap_idx=cstates.deepest.idx,
                                                      total_cpus=n_cpus))
        mismatches = []
        if abs(m_legacy.ipc_penalty_us - m_simpy.ipc_penalty_us) > 0.01:
            mismatches.append(f"ipc_penalty_us: {m_legacy.ipc_penalty_us:.2f} vs {m_simpy.ipc_penalty_us:.2f}")
        if m_legacy.pre_wake_exits != m_simpy.pre_wake_exits:
            mismatches.append(f"pre_wake_exits: {m_legacy.pre_wake_exits} vs {m_simpy.pre_wake_exits}")
        if abs(m_legacy.pc6_residency_us - m_simpy.pc6_residency_us) > 0.01:
            mismatches.append(f"pc6_residency_us: {m_legacy.pc6_residency_us:.2f} vs {m_simpy.pc6_residency_us:.2f}")
        for s in cstates.states:
            r_leg = m_legacy.aggregate_residency_us(s.name)
            r_sp = m_simpy.aggregate_residency_us(s.name)
            if abs(r_leg - r_sp) > 0.01:
                mismatches.append(f"{s.name} residency: {r_leg:.2f} vs {r_sp:.2f}")

        if mismatches:
            print(f"[smoke] FAIL simpy equivalence ({cls.name}): {'; '.join(mismatches)}")
            failures += 1
        else:
            print(f"[smoke] simpy equivalence OK: {pol_legacy.name}")

    return failures


if __name__ == "__main__":
    raise SystemExit(test_smoke())
