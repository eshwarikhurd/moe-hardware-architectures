"""Device interconnect.

In scope: one-hop all-to-all (NVLink-style): any device reaches any other in one hop, so
all-to-all time is the busiest device's bytes over the link bandwidth (see ``cost.py``).
The 3D torus was dropped from scope on 2026-11-16; adding it would mean weighting each
message by its hop count here.
"""

from __future__ import annotations


def hops(src: int, dst: int) -> int:
    return 0 if src == dst else 1
