"""schedutil cpufreq governor (P-state). For C-state purposes the governor is
identical to menu; this stub just labels the policy so validation can split
P-state vs C-state effects.
"""

from gscap_sim.policies.menu import MenuPolicy


class SchedutilPolicy(MenuPolicy):
    name = "schedutil"
