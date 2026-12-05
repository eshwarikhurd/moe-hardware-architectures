"""Stage 2: characterize a trace (feeds report Section 3).

Planned measurements, each split by domain:
- expert popularity per layer (how skewed routing is)
- reuse: how often an expert chosen for token t is chosen again for token t+1
- cross-layer predictability: how well layer N's experts predict layer N+1's
- co-occurrence: how often two experts are chosen by the same token
"""

from __future__ import annotations
