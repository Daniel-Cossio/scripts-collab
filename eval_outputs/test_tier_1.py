import asyncio
import time
from typing import Optional


class AsyncTokenBucket:
    """Asynchronous token bucket rate limiter."""

    def __init__(self, capacity: float, refill_rate: float) -> None:
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    async def acquire(self, tokens: float = 1.0) -> bool:
        """Try to consume tokens immediately. Returns True if available."""
        async with self._lock:
            self._refill()
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    async def wait_for_tokens(
        self, tokens: float = 1.0, timeout: Optional[float] = None
    ) -> bool:
        """Wait until enough tokens are available, then consume them.

        Returns True on success, False if timeout expires first.
        """
        deadline: Optional[float] = None
        if timeout is not None:
            deadline = time.monotonic() + timeout

        while True:
            async with self._lock:
                self._refill()
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    return True

                # Calculate how long until enough tokens will be available
                deficit = tokens - self.tokens
                wait_time = deficit / self.refill_rate

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    wait_time = min(wait_time, remaining)

            await asyncio.sleep(wait_time)


# ─── Tests ────────────────────────────────────────────────────────────────────

import pytest


@pytest.fixture
def bucket():
    return AsyncTokenBucket(capacity=10.0, refill_rate=5.0)


class TestAcquire:
    """Tests for immediate acquire."""

    @pytest.mark.asyncio
    async def test_acquire_succeeds_when_tokens_available(self, bucket):
        result = await bucket.acquire(3.0)
        assert result is True
        assert bucket.tokens == pytest.approx(7.0, abs=0.1)

    @pytest.mark.asyncio
    async def test_acquire_fails_when_tokens_exhausted(self, bucket):
        # Drain the bucket
        await bucket.acquire(10.0)
        result = await bucket.acquire(1.0)
        assert result is False

    @pytest.mark.asyncio
    async def test_acquire_exact_capacity(self, bucket):
        result = await bucket.acquire(10.0)
        assert result is True
        assert bucket.tokens == pytest.approx(0.0, abs=0.01)


class TestRefill:
    """Tests for token refill over time."""

    @pytest.mark.asyncio
    async def test_tokens_refill_over_time(self, bucket):
        await bucket.acquire(10.0)  # Drain
        assert bucket.tokens == pytest.approx(0.0, abs=0.01)

        await asyncio.sleep(1.0)  # 1 second passes, 5 tokens should refill

        result = await bucket.acquire(5.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_refill_capped_at_capacity(self):
        b = AsyncTokenBucket(capacity=5.0, refill_rate=10.0)
        await asyncio.sleep(1.0)  # Would add 10 tokens but capped at 5
        result = await b.acquire(5.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_partial_refill(self):
        b = AsyncTokenBucket(capacity=10.0, refill_rate=2.0)
        await b.acquire(10.0)  # Drain
        await asyncio.sleep(1.0)  # 2 tokens refill
        result = await b.acquire(2.0)
        assert result is True


class TestWaitForTokens:
    """Tests for wait_for_tokens."""

    @pytest.mark.asyncio
    async def test_wait_for_tokens_immediate_success(self, bucket):
        result = await bucket.wait_for_tokens(3.0)
        assert result is True
        assert bucket.tokens == pytest.approx(7.0, abs=0.1)

    @pytest.mark.asyncio
    async def test_wait_for_tokens_waits_and_succeeds(self, bucket):
        await bucket.acquire(10.0)  # Drain
        # Need 3 tokens, refill_rate=5, so ~0.6s needed
        result = await bucket.wait_for_tokens(3.0, timeout=2.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_wait_for_tokens_timeout(self, bucket):
        await bucket.acquire(10.0)  # Drain
        # Need 10 tokens, refill_rate=5, so ~2s needed; timeout=0.5s
        result = await bucket.wait_for_tokens(10.0, timeout=0.5)
        assert result is False

    @pytest.mark.asyncio
    async def test_wait_for_tokens_no_timeout_waits_indefinitely(self):
        b = AsyncTokenBucket(capacity=5.0, refill_rate=5.0)
        await b.acquire(5.0)  # Drain
        # Need 5 tokens, refill_rate=5, so ~1s needed
        result = await b.wait_for_tokens(5.0)
        assert result is True


class TestConcurrency:
    """Tests for concurrent access safety."""

    @pytest.mark.asyncio
    async def test_concurrent_tasks_acquire_safely(self):
        b = AsyncTokenBucket(capacity=10.0, refill_rate=0.0)  # No refill
        results = []

        async def try_acquire():
            r = await b.acquire(1.0)
            results.append(r)

        tasks = [asyncio.create_task(try_acquire()) for _ in range(15)]
        await asyncio.gather(*tasks)

        # Exactly 10 should succeed (capacity=10, no refill)
        assert sum(1 for r in results if r is True) == 10
        assert sum(1 for r in results if r is False) == 5

    @pytest.mark.asyncio
    async def test_concurrent_wait_for_tokens(self):
        b = AsyncTokenBucket(capacity=5.0, refill_rate=5.0)
        await b.acquire(5.0)  # Drain

        async def wait_and_acquire():
            return await b.wait_for_tokens(1.0, timeout=3.0)

        tasks = [asyncio.create_task(wait_and_acquire()) for _ in range(5)]
        results = await asyncio.gather(*tasks)

        # All 5 should eventually succeed (5 tokens refilled over 1s)
        assert all(results)
        assert b.tokens == pytest.approx(0.0, abs=0.5)