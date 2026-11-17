"""Stage 3: replay a trace for one config.

Outputs per run: fast-tier hit rate, all-to-all bytes, load imbalance
(max tokens per device / mean) and estimated time per layer. Each token gets a home
device (round-robin); dispatch to a remote device is counted once per device per token.
"""

from __future__ import annotations
