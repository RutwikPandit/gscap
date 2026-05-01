"""Metric accumulators consumed by validate/ + sweep/.

Each idle window the engine credits carries a `scale_factor` >= 1.0 so we
can subsample (200 events / state / CPU is more than enough to converge
menu's history) and still recover the full real-residency totals.

This module also tracks two architectural extensions added in the final
push:

  * Package C6 (PC6): when EVERY simulated CPU is in C6 simultaneously,
    the wall-clock time of that overlap is credited as PC6 residency.
    PC6 is not a state any policy chooses -- it emerges from per-core
    state selection.

  * Smart Exit / pre-wake discount: an entry decision tagged
    `pre_wake=True` (the Smart-Exit family of policies) signals that
    the C-state exit is overlapped with the busy window via an
    asynchronous hardware pre-wake. The IPC penalty for that exit is
    multiplied by `(1 - PRE_WAKE_HIT_RATE)`.

  * Tau-saturated IPC penalty: when the busy window after the exit is
    shorter than the recovery time `tau_us`, the penalty is scaled by
    `min(1, busy_us / tau_us)`. Long busy windows pay full; short ones
    pay proportionally less. Recovers the cost-model parameter `tau_us`
    that was previously dead code.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set

from gscap_sim.core.cost_model import CostModel
from gscap_sim.core.cstates import CState, CStateModel
from gscap_sim.policies.base import IdleDecision


# Fraction of the IPC penalty *avoided* by Smart-Exit pre-wake. Calibration
# point: PNW is "confident" only when CoV < 1.5 over >=4 samples; under
# that condition the EMA estimate's IQR is approximately +/- 30% of the
# mean, so the pre-wake fires ahead-of-actual ~70% of the time and overlaps
# the bulk of the exit_latency. Conservative default 0.7. Sweep-able.
PRE_WAKE_HIT_RATE = 0.70


@dataclass
class Metrics:
    cstates: CStateModel
    total_cpus: int = -1                     # -1 = unknown -> PC6 disabled
    residency_us: Dict[int, Dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))
    idle_energy_uJ: Dict[int, Dict[str, float]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(float)))
    ipc_penalty_us: float = 0.0
    decisions: List[IdleDecision] = field(default_factory=list)
    exits: List[dict] = field(default_factory=list)
    total_runtime_us: int = 0
    total_idle_us: int = 0
    # Package-C6 overlap accounting
    pc6_residency_us: float = 0.0
    pc6_energy_savings_uJ: float = 0.0
    _c6_active_cpus: Set[int] = field(default_factory=set)
    _pc6_open_t_us: int = -1                  # -1 means not currently in PC6
    # Smart-Exit instrumentation (count, not just energy)
    pre_wake_exits: int = 0
    full_penalty_exits: int = 0
    # Bad-C6 decisions: idle window shorter than C6 target residency.
    # The CPU paid the C6 entry/exit cost without earning the residency
    # discount.  This is a non-circular signal of governor mistakes
    # (independent of the cost-model alpha) and discriminates between
    # tiers that simply enter C6 less from tiers that enter C6 better.
    c6_entries: int = 0
    bad_c6_entries: int = 0

    def record_decision(self, cpu: int, decision: IdleDecision) -> None:
        self.decisions.append(decision)

    def add_residency(self, cpu: int, state: CState, dur_us: int) -> None:
        self.residency_us[cpu][state.name] += dur_us

    def add_idle_energy(self, cpu: int, state: CState, dur_us: int) -> None:
        self.idle_energy_uJ[cpu][state.name] += state.energy_uJ(dur_us)

    # -- PC6 tracking ---------------------------------------------------

    def on_c6_entry(self, cpu: int, t_us: int) -> None:
        if self.total_cpus <= 0:
            return
        self._c6_active_cpus.add(cpu)
        if (len(self._c6_active_cpus) >= self.total_cpus
                and self._pc6_open_t_us < 0):
            self._pc6_open_t_us = t_us

    def on_c6_exit(self, cpu: int, t_us: int) -> None:
        if self.total_cpus <= 0:
            return
        if self._pc6_open_t_us >= 0:
            # Closing the PC6 window because at least one core is leaving.
            self.pc6_residency_us += max(0, t_us - self._pc6_open_t_us)
            self._pc6_open_t_us = -1
        self._c6_active_cpus.discard(cpu)

    # -- exits ----------------------------------------------------------

    def record_exit(self, cpu: int, state: CState, idle_dur_us: int,
                    t_exit_us: int, cost: CostModel,
                    wake_count: float = 1.0,
                    busy_us: int = 0,
                    pre_wake: bool = False) -> None:
        """Per-exit IPC penalty.

        Model:
            penalty_us = alpha * exit_latency_us * wake_count
                       * saturation(busy_us, tau_us)
                       * (1 - PRE_WAKE_HIT_RATE if pre_wake else 1)

        where saturation = min(1, busy_us / tau_us). When the busy window
        after the exit is shorter than the recovery time tau, the
        pipeline never fully warmed up so we pay proportionally less
        IPC penalty. When busy_us >= tau, we pay full alpha*exit_latency.

        `pre_wake=True` means the policy entered with Smart-Exit and the
        wake-up was overlapped with the busy window via a hardware async
        pre-wake. We discount the penalty by the configured hit rate.

        Only deep-state exits (>= C3 in latency) contribute meaningful
        microarchitectural cost.
        """
        if state.exit_latency_us < 30:
            return
        # bad-C6 bookkeeping (counted before the alpha-weighted penalty
        # so this metric remains independent of cost-model fitting).
        if state.name == "C6":
            self.c6_entries += 1
            if idle_dur_us < state.target_residency_us:
                self.bad_c6_entries += 1
        # tau saturation -- recovers the dead `tau_us` parameter.
        tau = max(1.0, float(getattr(cost, "tau_us", 1500.0)))
        sat = 1.0
        if busy_us > 0:
            sat = min(1.0, busy_us / tau)
        # pre-wake discount
        discount = (1.0 - PRE_WAKE_HIT_RATE) if pre_wake else 1.0
        penalty = (cost.alpha_ipc_max * state.exit_latency_us
                   * wake_count * sat * discount)
        self.ipc_penalty_us += penalty
        if pre_wake:
            self.pre_wake_exits += 1
        else:
            self.full_penalty_exits += 1
        if len(self.exits) < 200:
            self.exits.append({"cpu": cpu, "state": state.name,
                               "idle_us": idle_dur_us, "t_us": t_exit_us,
                               "wake_count": wake_count,
                               "busy_us": busy_us,
                               "pre_wake": pre_wake,
                               "saturation": sat,
                               "penalty_us": penalty})

    def finalize(self) -> None:
        # If the simulation ended while still in PC6, close that window
        # at the last seen IDLE_END timestamp (max of any exit). We do
        # not have a direct end-of-trace timestamp here, so we leave any
        # open PC6 window uncredited (conservative: never overstate PC6).
        agg_idle = 0.0
        for by_state in self.residency_us.values():
            agg_idle += sum(by_state.values())
        self.total_idle_us = int(agg_idle)
        # PC6 energy savings = (sum_of_per_core_C6_power - PC6_power)
        #                    × pc6_residency_us
        # i.e., the additional savings beyond per-core C6.
        if self.pc6_residency_us > 0 and self.cstates.package_states:
            pc6 = self.cstates.package_state_by_name("PC6")
            c6 = self.cstates._by_name.get("C6")
            if pc6 is not None and c6 is not None and self.total_cpus > 0:
                # Pkg power "saved" relative to all-cores-in-C6:
                # pc6.power_uW is the additional package leakage savings
                # (uncore + LLC + ring power-gated) on top of per-core C6.
                # Energy = power * time. With power in uW and time in us,
                # energy in uJ = power_uW * time_us / 1_000_000.
                # (1 uW * 1 us = 1e-12 J = 1e-6 uJ; identity check:
                # 1e6 uW * 1e6 us / 1e6 = 1e6 uJ = 1 J, i.e. 1 W * 1 s.)
                pkg_savings_uW = pc6.power_uW
                self.pc6_energy_savings_uJ = (
                    pkg_savings_uW * self.pc6_residency_us / 1_000_000.0)

    def aggregate_residency_us(self, state_name: str) -> float:
        if state_name == "PC6":
            return self.pc6_residency_us
        return sum(by_state.get(state_name, 0.0)
                   for by_state in self.residency_us.values())

    @property
    def bad_c6_rate(self) -> float:
        """Fraction of C6 entries whose actual idle was below target_residency.

        Independent of the cost-model alpha (counts decisions, not energy),
        so this is a clean discriminator between policies in the Pareto
        analysis: a tier that enters C6 less *and* enters it more wisely
        beats one that just enters less.
        """
        if self.c6_entries <= 0:
            return 0.0
        return self.bad_c6_entries / self.c6_entries

    def aggregate_idle_energy_J(self) -> float:
        total_uJ = 0.0
        for by_state in self.idle_energy_uJ.values():
            total_uJ += sum(by_state.values())
        # Subtract additional package savings from PC6 overlap.
        total_uJ -= self.pc6_energy_savings_uJ
        return total_uJ / 1_000_000.0
