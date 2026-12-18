"""A cap on LLM calls per time window, to bound spend (deployment-plan.md §8.4).

Sliding window: at most `max_calls` LLM calls in any `window_s` seconds. Every attempt
counts, failed ones included, because a failed call may still be billed. Cache hits and
empty results never reach the LLM, so they don't count.

The count lives in memory: each API process has its own, and a restart resets it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class LLMCallLimiter:
    def __init__(
        self, max_calls: int, window_s: float, clock: Callable[[], float] = time.monotonic
    ):
        self.max_calls = max_calls  # 0 = no limit
        self.window_s = window_s
        self._clock = clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()  # the API serves requests from worker threads

    @property
    def enabled(self) -> bool:
        return self.max_calls > 0

    def _expire(self, now: float) -> None:
        while self._calls and now - self._calls[0] >= self.window_s:
            self._calls.popleft()

    def try_acquire(self) -> bool:
        """Record a call and return True, or return False if the limit is reached."""
        if not self.enabled:
            return True
        with self._lock:
            now = self._clock()
            self._expire(now)
            if len(self._calls) >= self.max_calls:
                return False
            self._calls.append(now)
            return True

    def used(self) -> int:
        """LLM calls made in the current window."""
        with self._lock:
            self._expire(self._clock())
            return len(self._calls)

    def resets_in_s(self) -> float | None:
        """Seconds until the oldest call leaves the window; None if nothing is counted."""
        with self._lock:
            now = self._clock()
            self._expire(now)
            if not self._calls:
                return None
            return max(0.0, self.window_s - (now - self._calls[0]))
