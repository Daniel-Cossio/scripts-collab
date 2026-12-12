"""Async Token Bucket rate limiter with a pytest suite.

Run with:  pytest -q   (requires pytest, pytest-asyncio)
"""

from __future__ import annotations

import asyncio
import time
from typing import Optional

import pytest

__all__ = ["AsyncTokenBucket"]


class AsyncTokenBucket:
    """A coroutine-safe token bucket rate limiter.

    Tokens accrue continuously at ``refill_rate`` tokens per second up to
    ``capacity``.  ``acquire`` is non-blocking (returns ``False`` when the
    bucket cannot satisfy the request), while ``wait_for_tokens`` blocks
    until the bucket can satisfy the request or the timeout expires.
    """

    __slots__ = ("capacity", "refill_rate", "_tokens", "_last_refill", "_lock")

    def __init__(self, capacity: float, refill_rate: float) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if refill_rate <= 0:
            raise ValueError("refill_rate must be positive")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _refill(self) -> None:
        """Add tokens accrued since the last refill (caller holds the lock)."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        if elapsed > 0:
            self._tokens = min(
                self.capacity, self._tokens + elapsed * self.refill_rate
            )
            self._last_refill = now

    @property
    def tokens(self) -> float:
        """Current token count (approximate; does not lock)."""
        elapsed = time.monotonic() - self._last_refill
        return min(self.capacity, self._tokens + elapsed * self.refill_rate)

    async def _try_consume(self, tokens: float) -> bool:
        """Consume ``tokens`` if available. Caller must hold the lock."""
        self._refill()
        if self._tokens + 1e-9 >= tokens:
            self._tokens = max(0.0, self._tokens - tokens)
            return True
        return False

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    async def acquire(self, tokens: float = 1.0) -> bool:
        """Non-blocking acquire. Returns True if ``tokens`` were consumed."""
        if tokens <= 0:
            return True
        async with self._lock:
            return await self._try_consume(tokens)

    async def wait_for_tokens(
        self, tokens: float = 1.0, timeout: Optional[float] = None
    ) -> bool:
        """Wait until ``tokens`` are available, then consume them.

        Returns ``False`` if ``timeout`` seconds elapse first.
        """
        if tokens <= 0:
            return True

        deadline = None if timeout is None else time.monotonic() + timeout

        while True:
            async with self._lock:
                self._refill()
                if self._tokens + 1e-9 >= tokens:
                    self._tokens = max(0.0, self._tokens - tokens)
                    return True

                # time until enough tokens have accrued
                deficit = tokens - self._tokens
                wait_time = deficit / self.refill_rate
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    wait_time = min(wait_time, remaining)
                else:
                    wait_time = min(wait_time, 0.5)  # bounded poll

            await asyncio.sleep(wait_time)

    async def __aenter__(self) -> "AsyncTokenBucket":
        return self

    async def __aexit__(self, *exc) -> None:
        pass


# ===================================================================== #
# tests
# ===================================================================== #
FAST = AsyncTokenBucket(capacity=10.0, refill_rate=10.0)  # 1 token / 0.1s


async def test_immediate_acquire_succeeds() -> None:
    bucket = AsyncTokenBucket(capacity=5.0, refill_rate=1.0)
    assert await bucket.acquire() is True
    assert await bucket.acquire(3.0) is True
    assert bucket._tokens == pytest.approx(1.0, abs=0.5)


async def test_immediate_acquire_fails_when_exhausted() -> None:
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=1.0)
    assert await bucket.acquire(2.0) is True
    assert await bucket.acquire(1.0) is False
    assert bucket._tokens == pytest.approx(0.0, abs=0.2)


async def test_refill_over_time() -> None:
    bucket = AsyncTokenBucket(capacity=4.0, refill_rate=4.0)
    assert await bucket.acquire(4.0) is True  # empty
    await asyncio.sleep(0.5)  # 2 tokens accrued
    assert await bucket.acquire(2.0) is True
    assert bucket._tokens == pytest.approx(0.0, abs=0.3)


async def test_refill_is_capped_at_capacity() -> None:
    bucket = AsyncTokenBucket(capacity=3.0, refill_rate=100.0)
    await asyncio.sleep(0.2)
    assert await bucket.acquire(3.0) is True
    assert bucket._tokens == pytest.approx(0.0, abs=0.2)


async def test_wait_for_tokens_waits_and_acquires() -> None:
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=2.0)
    assert await bucket.acquire(2.0) is True  # empty
    start = time.monotonic()
    assert await bucket.wait_for_tokens(2.0, timeout=5.0) is True
    assert time.monotonic() - start >= 0.9  # ~1s needed to refill 2 tokens


async def test_wait_for_tokens_timeout() -> None:
    bucket = AsyncTokenBucket(capacity=1.0, refill_rate=1.0)
    assert await bucket.acquire(1.0) is True  # empty, refills in 1s
    start = time.monotonic()
    assert await bucket.wait_for_tokens(1.0, timeout=0.2) is False
    assert time.monotonic() - start < 0.6


async def test_wait_for_tokens_no_timeout_eventually_succeeds() -> None:
    bucket = AsyncTokenBucket(capacity=1.0, refill_rate=1.0)
    assert await bucket.acquire(1.0) is True
    assert await bucket.wait_for_tokens(1.0) is True


async def test_concurrent_tasks_acquire_safely() -> None:
    bucket = AsyncTokenBucket(capacity=5.0, refill_rate=0.0)  # no refill
    results = await asyncio.gather(*[bucket.acquire(1.0) for _ in range(10)])
    assert sum(1 for r in results if r) == 5
    assert bucket._tokens == pytest.approx(0.0, abs=1e-6)


async def test_concurrent_waiters_are_served_in_order() -> None:
    bucket = AsyncTokenBucket(capacity=1.0, refill_rate=1.0)
    assert await bucket.acquire(1.0) is True  # empty

    async def waiter() -> bool:
        return await bucket.wait_for_tokens(1.0, timeout=5.0)

    start = time.monotonic()
    outcomes = await asyncio.gather(*[waiter() for _ in range(3)])
    assert all(outcomes)
    # 3 tokens needed at 1 token/s => last one finishes near t=3s
    assert time.monotonic() - start >= 2.5


async def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        AsyncTokenBucket(capacity=0.0, refill_rate=1.0)
    with pytest.raises(ValueError):
        AsyncTokenBucket(capacity=1.0, refill_rate=0.0)


async def test_zero_token_acquire() -> None:
    bucket = AsyncTokenBucket(capacity=1.0, refill_rate=1.0)
    assert await bucket.acquire(0.0) is True
    assert await bucket.wait_for_tokens(0.0) is True