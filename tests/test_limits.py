"""Tests for the LLM call limiter."""

from recommender.limits import LLMCallLimiter


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_limit_and_sliding_window():
    clock = Clock()
    limiter = LLMCallLimiter(max_calls=2, window_s=100, clock=clock)
    assert limiter.try_acquire() and limiter.resets_in_s() == 100
    clock.now = 10
    assert limiter.try_acquire()
    assert not limiter.try_acquire() and limiter.used() == 2
    clock.now = 100  # the first call leaves the window
    assert limiter.used() == 1 and limiter.resets_in_s() == 10
    assert limiter.try_acquire() and not limiter.try_acquire()


def test_zero_means_no_limit():
    limiter = LLMCallLimiter(max_calls=0, window_s=100)
    assert all(limiter.try_acquire() for _ in range(1000))
    assert limiter.used() == 0 and limiter.resets_in_s() is None
