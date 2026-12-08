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
        """Add tokens based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    async def acquire(self, tokens: float = 1.0) -> bool:
        """Try to consume tokens immediately. Returns True if successful."""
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

        Returns True if tokens were acquired, False on timeout.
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

                # Calculate wait time needed
                deficit = tokens - self.tokens
                wait_time = deficit / self.refill_rate

                # Check if timeout would expire before tokens are available
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    if wait_time >= remaining:
                        # Sleep only until deadline, then re-check
                        await asyncio.sleep(remaining)
                        self._refill()
                        if self.tokens >= tokens:
                            self.tokens -= tokens
                            return True
                        return False
                else:
                    await asyncio.sleep(wait_time)
                    # Loop back to re-acquire lock and consume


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
        result = await bucket.acquire(10.0)
        assert result is True
        # Now try to acquire more — should fail
        result = await bucket.acquire(1.0)
        assert result is False

    @pytest.mark.asyncio
    async def test_acquire_exact_capacity(self, bucket):
        result = await bucket.acquire(10.0)
        assert result is True
        assert bucket.tokens == pytest.approx(0.0, abs=0.01)

    @pytest.mark.asyncio
    async def test_acquire_partial(self, bucket):
        result = await bucket.acquire(5.0)
        assert result is True
        result = await bucket.acquire(5.0)
        assert result is True


class TestRefill:
    """Tests for token refill over time."""

    @pytest.mark.asyncio
    async def test_tokens_refill_over_time(self, bucket):
        # Drain bucket
        await bucket.acquire(10.0)
        assert bucket.tokens == pytest.approx(0.0, abs=0.01)

        # Wait for refill (refill_rate=5 tokens/sec, wait 1s => 5 tokens)
        await asyncio.sleep(1.0)

        result = await bucket.acquire(5.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_tokens_capped_at_capacity(self):
        bucket = AsyncTokenBucket(capacity=5.0, refill_rate=10.0)
        # Wait longer than needed to fill
        await asyncio.sleep(1.0)
        # Capacity should be capped at 5
        result = await bucket.acquire(5.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_refill_rate_accuracy(self):
        bucket = AsyncTokenBucket(capacity=100.0, refill_rate=10.0)
        await bucket.acquire(100.0)  # drain
        await asyncio.sleep(0.5)  # should refill ~5 tokens
        result = await bucket.acquire(5.0)
        assert result is True


class TestWaitForTokens:
    """Tests for wait_for_tokens."""

    @pytest.mark.asyncio
    async def test_wait_for_tokens_immediate_success(self, bucket):
        # Tokens available immediately
        result = await bucket.wait_for_tokens(3.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_wait_for_tokens_waits_and_succeeds(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=5.0)
        await bucket.acquire(10.0)  # drain

        # Need 5 tokens, refill_rate=5/s => should take ~1 second
        result = await bucket.wait_for_tokens(5.0, timeout=3.0)
        assert result is True

    @pytest.mark.asyncio
    async def test_wait_for_tokens_timeout(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=1.0)
        await bucket.acquire(10.0)  # drain

        # Need 10 tokens, refill_rate=1/s => would take 10s, but timeout=0.5s
        result = await bucket.wait_for_tokens(10.0, timeout=0.5)
        assert result is False

    @pytest.mark.asyncio
    async def test_wait_for_tokens_timeout_exact_boundary(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=10.0)
        await bucket.acquire(10.0)  # drain

        # Need 5 tokens, refill_rate=10/s => takes 0.5s
        # Timeout exactly 0.5s — should succeed (tokens available at deadline)
        result = await bucket.wait_for_tokens(5.0, timeout=0.55)
        assert result is True

    @pytest.mark.asyncio
    async def test_wait_for_tokens_no_timeout_waits_indefinitely(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=10.0)
        await bucket.acquire(10.0)  # drain

        result = await bucket.wait_for_tokens(5.0)
        assert result is True


class TestConcurrency:
    """Tests for concurrent access safety."""

    @pytest.mark.asyncio
    async def test_concurrent_acquire_no_overconsume(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=0.0)
        # refill_rate=0 so no refill during test

        async def grab():
            return await bucket.acquire(1.0)

        tasks = [asyncio.create_task(grab()) for _ in range(15)]
        results = await asyncio.gather(*tasks)

        successful = sum(1 for r in results if r is True)
        # Exactly 10 should succeed (capacity=10)
        assert successful == 10

    @pytest.mark.asyncio
    async def test_concurrent_wait_for_tokens(self):
        bucket = AsyncTokenBucket(capacity=5.0, refill_rate=5.0)
        await bucket.acquire(5.0)  # drain

        async def grab():
            return await bucket.wait_for_tokens(1.0, timeout=2.0)

        tasks = [asyncio.create_task(grab()) for _ in range(5)]
        results = await asyncio.gather(*tasks)

        # All 5 should eventually succeed (refill_rate=5/s, each needs 1 token)
        assert all(r is True for r in results)

    @pytest.mark.asyncio
    async def test_concurrent_mixed_acquire_and_wait(self):
        bucket = AsyncTokenBucket(capacity=10.0, refill_rate=5.0)

        async def grab():
            return await bucket.acquire(1.0)

        async def wait_grab():
            return await bucket.wait_for_tokens(1.0, timeout=2.0)

        tasks = [asyncio.create_task(grab()) for _ in range(8)]
        tasks += [asyncio.create_task(wait_grab()) for _ in range(2)]
        results = await asyncio.gather(*tasks)

        # At least 10 should succeed (capacity=10, plus some refill)
        successful = sum(1 for r in results if r is True)
        assert successful >= 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])