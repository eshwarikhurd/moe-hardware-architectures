"""Per-device fast tier (HBM-like) in front of a slow tier (host DRAM over PCIe, or DDR).

Each device's fast tier holds ``capacity`` experts, shared across all layers, with LRU
replacement. Prefetched experts are inserted as most recently used, so a wrong prefetch
can evict an expert that was about to be needed. That cost is real and is counted.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable


class LRUTier:
    def __init__(self, capacity: int):
        self.capacity = max(int(capacity), 0)
        self._entries: OrderedDict[Hashable, None] = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def _insert(self, key: Hashable) -> None:
        if self.capacity == 0:
            return
        self._entries[key] = None
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def access(self, key: Hashable) -> bool:
        """Demand access. Returns True on a hit; on a miss the expert is loaded and kept."""
        if key in self._entries:
            self._entries.move_to_end(key)
            return True
        self._insert(key)
        return False

    def prefetch(self, key: Hashable) -> bool:
        """Load ``key`` ahead of time. Returns True if it had to be loaded (was absent)."""
        if key in self._entries:
            self._entries.move_to_end(key)
            return False
        self._insert(key)
        return True
