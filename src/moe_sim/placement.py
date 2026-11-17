"""Stage 3: assign each (layer, expert) to a device.

Policies:
- ``random`` / ``round_robin``: baselines.
- ``topology_aware``: per layer, build an expert co-occurrence graph from the training
  half of the trace and split it into ``num_devices`` groups of equal size, keeping
  experts that are often chosen together on the same device.
"""

from __future__ import annotations
