"""
Async Token Bucket Rate Limiter
"""

import asyncio
import time
from typing import Optional


class AsyncTokenBucket:
    """An asynchronous token bucket rate limiter.

    Args:
        capacity: Maximum number of tokens the bucket can hold.
        refill_rate: Tokens added per second.
    """

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity: float = capacity
        self.refill_rate: float = refill_rate
        self._tokens: float = capacity
        self._last_refill: float = time.monotonic()
        self._lock: asyncio.Lock = asyncio.Lock()

    def _refill(self) -> None:
        """Refill tokens based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> bool:
        """Try to consume tokens immediately.

        Returns True if tokens were consumed, False if not enough tokens available.
        """
        async with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    async def wait_for_tokens(
        self, tokens: float = 1.0, timeout: Optional[float] = None
    ) -> bool:
        """Wait until enough tokens are available, then consume them.

        Args:
            tokens: Number of tokens to consume.
            timeout: Maximum time to wait in seconds. None means wait forever.

        Returns True if tokens were consumed, False if timeout expired.
        """
        deadline: Optional[float] = None
        if timeout is not None:
            deadline = time.monotonic() + timeout

        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True

                # Calculate how long until enough tokens are available
                deficit = tokens - self._tokens
                wait_time = deficit / self.refill_rate

                # Check timeout
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    wait_time = min(wait_time, remaining)

                # Release lock while sleeping so other tasks can proceed
                # We need to release and re-acquire to allow concurrency
                self._lock.release()
                try:
                    await asyncio.sleep(wait_time)
                finally:
                    await self._lock.acquire()


# ─── Tests ───────────────────────────────────────────────────────────────────

import pytest


@pytest.fixture
def bucket() -> AsyncTokenBucket:
    """Create a bucket with capacity 5 and refill rate of 10 tokens/sec."""
    return AsyncTokenBucket(capacity=5, refill_rate=10)


@pytest.mark.asyncio
async def test_immediate_acquire_succeeds(bucket: AsyncTokenBucket) -> None:
    """Immediate acquire succeeds when tokens are available."""
    assert await bucket.acquire(1.0) is True
    assert await bucket.acquire(2.0) is True
    assert await bucket.acquire(2.0) is True


@pytest.mark.asyncio
async def test_immediate_acquire_fails_when_exhausted(bucket: AsyncTokenBucket) -> None:
    """Immediate acquire fails when tokens are exhausted."""
    assert await bucket.acquire(5.0) is True
    assert await bucket.acquire(1.0) is False


@pytest.mark.asyncio
async def test_tokens_refill_over_time(bucket: AsyncTokenBucket) -> None:
    """Tokens refill correctly over time."""
    # Drain the bucket
    assert await bucket.acquire(5.0) is True
    assert await bucket.acquire(1.0) is False

    # Wait for refill (10 tokens/sec, so 0.3s gives ~3 tokens)
    await asyncio.sleep(0.3)
    assert await bucket.acquire(3.0) is True


@pytest.mark.asyncio
async def test_wait_for_tokens_succeeds_after_refill(
    bucket: AsyncTokenBucket,
) -> None:
    """wait_for_tokens successfully waits and acquires when tokens refill."""
    # Drain the bucket
    assert await bucket.acquire(5.0) is True

    # Wait for tokens with a generous timeout
    result = await bucket.wait_for_tokens(3.0, timeout=1.0)
    assert result is True


@pytest.mark.asyncio
async def test_wait_for_tokens_timeout(bucket: AsyncTokenBucket) -> None:
    """wait_for_tokens returns False on timeout."""
    # Drain the bucket
    assert await bucket.acquire(5.0) is True

    # Request more tokens than can be refilled within timeout
    # refill_rate=10 tokens/sec, timeout=0.05s gives ~0.5 tokens
    result = await bucket.wait_for_tokens(10.0, timeout=0.05)
    assert result is False


@pytest.mark.asyncio
async def test_concurrent_tasks_acquire_safely() -> None:
    """Concurrent tasks acquiring tokens safely without over-consuming."""
    bucket = AsyncTokenBucket(capacity=10, refill_rate=0)  # No refill

    results: list[bool] = []

    async def try_acquire() -> bool:
        result = await bucket.acquire(1.0)
        results.append(result)
        return result

    # Launch 15 concurrent tasks, only 10 should succeed
    tasks = [asyncio.create_task(try_acquire()) for _ in range(15)]
    await asyncio.gather(*tasks)

    successes = sum(1 for r in results if r)
    assert successes == 10
    assert len(results) == 15


@pytest.mark.asyncio
async def test_concurrent_wait_for_tokens() -> None:
    """Concurrent wait_for_tokens tasks all eventually succeed."""
    bucket = AsyncTokenBucket(capacity=2, refill_rate=100)  # Fast refill

    results: list[bool] = []

    async def wait_and_acquire() -> bool:
        result = await bucket.wait_for_tokens(1.0, timeout=2.0)
        results.append(result)
        return result

    tasks = [asyncio.create_task(wait_and_acquire()) for _ in range(5)]
    await asyncio.gather(*tasks)

    assert all(results)
    assert len(results) == 5