"""performance cpufreq governor (P-state pinned to f_max).

For C-state behavior, performance still uses menu underneath -- it pins
frequency, not idle depth. This stub exists so the simulator can label the
P-state validation correctly.
"""

from gscap_sim.policies.menu import MenuPolicy


class PerformancePolicy(MenuPolicy):
    name = "performance"
