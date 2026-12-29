"""Small in-memory rate limiter for a single-instance deployment."""
from collections import deque
from time import monotonic


class RateLimiter:
    def __init__(self, window_seconds: float = 60.0, clock=monotonic):
        self.window = window_seconds
        self.clock = clock
        self.hits: dict[str, deque] = {}

    def allow(self, limits: dict[str, int]) -> bool:
        """Record one hit against every key, only if all keys are under their limit."""
        now = self.clock()
        for key in list(self.hits):
            queue = self.hits[key]
            while queue and now - queue[0] >= self.window:
                queue.popleft()
            if not queue:
                del self.hits[key]
        if any(len(self.hits.get(key, ())) >= limit for key, limit in limits.items()):
            return False
        for key in limits:
            self.hits.setdefault(key, deque()).append(now)
        return True
