"""Event-driven simulation engine and metric accumulation.

Built on top of the SimPy discrete-event simulation framework
(https://simpy.readthedocs.io/).  The SimPy environment schedules
events on a priority min-heap and advances virtual time; our engine
drives CPU idle-state decisions and GPU synchronization notifications
through SimPy processes.
"""
