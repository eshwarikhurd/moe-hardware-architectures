"""Stage 3: per-device fast tier (HBM-like) in front of a slow tier.

Each device's fast tier holds ``fast_tier_fraction`` of the experts it owns, shared
across all layers. Policies: ``lru`` and ``lru_prefetch`` (LRU plus experts the
predictor suggests for the next layer).
"""

from __future__ import annotations
