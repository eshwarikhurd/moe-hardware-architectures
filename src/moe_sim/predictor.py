"""Stage 3: the hardware expert predictor proposed on slide 17.

A transition table counts, for each layer N, how often expert i at layer N is followed
by expert j at layer N+1. It is fitted on the training half of the trace and prefetches
the ``prefetch_k`` most likely next-layer experts.
"""

from __future__ import annotations
