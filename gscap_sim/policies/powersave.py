"""powersave cpufreq governor (P-state pinned to f_min). Same C-state caveat
as performance.py."""

from gscap_sim.policies.menu import MenuPolicy


class PowersavePolicy(MenuPolicy):
    name = "powersave"
