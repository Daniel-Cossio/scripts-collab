import asyncio
import time
from typing import Optional

import pytest
import pytest_asyncio


class AsyncTokenBucket:
    """Async-safe Token Bucket rate limiter."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity: float = capacity
        self.refill_rate: float = refill_rate
        self._tokens: float = capacity
        self._last_refill: float = time.monotonic()
        self._lock: asyncio.Lock = asyncio.Lock()

    def _refill(self) -> None:
        """Add tokens based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now

    async def acquire(self, tokens: float = 1.0) -> bool:
        """Try to consume tokens immediately. Returns True on success, False otherwise."""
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

        Returns True if tokens were acquired, False if timeout expired.
        """
        deadline: Optional[float] = None
        if timeout is not None:
            deadline = time.monotonic() + timeout

        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True

            # Calculate how long to wait before retrying
            # Tokens needed: tokens - current_tokens
            # Time needed: (tokens - current_tokens) / refill_rate
            async with self._lock:
                deficit = tokens - self._tokens
            wait_time = deficit / self.refill_rate if self.refill_rate > 0 else 0.0

            # Cap the wait time to avoid sleeping too long
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                wait_time = min(wait_time, remaining)
            else:
                # Cap at a reasonable interval to stay responsive
                wait_time = min(wait_time, 0.05)

            await asyncio.sleep(wait_time)


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

pytest_plugins = ("pytest_asyncio",)


@pytest.fixture
def bucket() -> AsyncTokenBucket:
    """Create a bucket with capacity=10, refill_rate=5 tokens/sec."""
    return AsyncTokenBucket(capacity=10, refill_rate=5)


@pytest.mark.asyncio
async def test_immediate_acquire_succeeds(bucket: AsyncTokenBucket) -> None:
    """Immediate acquire succeeds when tokens are available."""
    result = await bucket.acquire(3)
    assert result is True
    # Internal state should reflect consumed tokens
    async with bucket._lock:
        bucket._refill()
        assert bucket._tokens >= 6.5  # 10 - 3 = 7, allow small timing drift


@pytest.mark.asyncio
async def test_immediate_acquire_fails_when_exhausted() -> None:
    """Immediate acquire fails when tokens are exhausted."""
    bucket = AsyncTokenBucket(capacity=2, refill_rate=0.1)
    assert await bucket.acquire(2) is True
    assert await bucket.acquire(1) is False


@pytest.mark.asyncio
async def test_tokens_refill_over_time() -> None:
    """Tokens refill correctly over time."""
    bucket = AsyncTokenBucket(capacity=5, refill_rate=10)  # 10 tokens/sec
    # Drain all tokens
    assert await bucket.acquire(5) is True
    assert await bucket.acquire(1) is False

    # Wait 0.3 seconds -> should refill ~3 tokens
    await asyncio.sleep(0.3)

    assert await bucket.acquire(2) is True
    # Should have ~1 token left (3 refilled - 2 consumed)
    assert await bucket.acquire(0.5) is True


@pytest.mark.asyncio
async def test_wait_for_tokens_succeeds_after_refill() -> None:
    """wait_for_tokens successfully waits and acquires when tokens refill."""
    bucket = AsyncTokenBucket(capacity=1, refill_rate=10)  # 10 tokens/sec
    # Drain the bucket
    assert await bucket.acquire(1) is True

    # Wait for tokens - should succeed within ~0.1s (need 1 token at 10/sec)
    start = time.monotonic()
    result = await bucket.wait_for_tokens(1, timeout=2.0)
    elapsed = time.monotonic() - start

    assert result is True
    assert elapsed < 1.0  # Should not take the full timeout


@pytest.mark.asyncio
async def test_wait_for_tokens_timeout() -> None:
    """wait_for_tokens returns False on timeout."""
    bucket = AsyncTokenBucket(capacity=1, refill_rate=0.5)  # Very slow refill
    # Drain the bucket
    assert await bucket.acquire(1) is True

    # Try to wait for 5 tokens with a short timeout - should fail
    start = time.monotonic()
    result = await bucket.wait_for_tokens(5, timeout=0.2)
    elapsed = time.monotonic() - start

    assert result is False
    assert elapsed < 0.5  # Should return close to the timeout


@pytest.mark.asyncio
async def test_concurrent_tasks_acquire_safely() -> None:
    """Concurrent tasks acquiring tokens safely without over-allocation."""
    capacity = 10
    bucket = AsyncTokenBucket(capacity=capacity, refill_rate=0)  # No refill

    success_count = 0
    lock = asyncio.Lock()

    async def try_acquire() -> None:
        nonlocal success_count
        result = await bucket.acquire(1)
        if result:
            async with lock:
                success_count += 1

    # Launch more tasks than capacity
    tasks = [asyncio.create_task(try_acquire()) for _ in range(20)]
    await asyncio.gather(*tasks)

    # Exactly `capacity` tasks should have succeeded
    assert success_count == capacity