"""Stage 3: per-layer time estimate (every assumption is stated in configs/base.yaml).

T_layer = max_d(tokens_d * flops_per_token / peak)
          + a2a_bytes / bw_link
          + misses * expert_bytes / bw_slow
"""

from __future__ import annotations
