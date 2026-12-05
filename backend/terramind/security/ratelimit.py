"""In-process sliding-window rate limiter (per client key + route class).

Suitable for a single API instance. Multi-instance deployments must put a shared limiter (e.g. Redis or the
reverse proxy) in front; see docs/SECURITY.md.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > window_s:
                q.popleft()
            if len(q) >= limit:
                return False, window_s - (now - q[0])
            q.append(now)
            if len(self._hits) > 100_000:  # bound memory under key-spraying
                for k in list(self._hits)[:50_000]:
                    del self._hits[k]
            return True, 0.0

    def reset(self):
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()
