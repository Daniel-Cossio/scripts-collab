#!/usr/bin/env python3
"""
Suites de evaluación objetiva (Golden Tests independientes) para el benchmark Multi-Tier:
1. swe_concurrency_golden: Implementación AsyncTokenBucket + 7 golden tests de concurrencia.
2. reasoning_algo_golden: Implementación TTLLRUCache O(1) con reloj inyectable + 7 golden tests.
3. long_context_needle: Razonamiento cross-file sobre codebase sintético largo (multi-needle).
4. tool_calling_json: Validación estricta de JSON y esquema de llamadas a herramientas.
"""

import ast
import json
import re
import subprocess
from pathlib import Path

# ==============================================================================
# 1. PROBE: AsyncTokenBucket (Golden Tests independientes)
# ==============================================================================

PROMPT_SWE_CONCURRENCY = """Implement an asynchronous Token Bucket rate limiter in Python.

Requirements:
1. Define class `AsyncTokenBucket`:
   - `__init__(self, capacity: float, refill_rate: float)`: `capacity` is max tokens, `refill_rate` is tokens added per second. Bucket starts full (`tokens = capacity`).
   - `async def acquire(self, tokens: float = 1.0) -> bool`: Consumes `tokens` immediately if available and returns True. If not enough tokens (including if `tokens > capacity`), returns False immediately without waiting.
   - `async def wait_for_tokens(self, tokens: float = 1.0, timeout: float = None) -> bool`: Waits asynchronously until enough tokens are available to consume, then consumes them and returns True. If `tokens > capacity`, returns False immediately. If `timeout` expires before tokens are available (including `timeout == 0` when insufficient), returns False.
   - CRITICAL: Ensure coroutine-safety using `asyncio.Lock`, and do NOT hold the lock while sleeping in `wait_for_tokens` so other coroutines can still call `acquire` or `wait_for_tokens`.

Output ONLY the executable Python implementation inside a single ```python block. Do NOT include any tests."""

GOLDEN_TESTS_TOKEN_BUCKET = """
import asyncio
import time
import pytest

@pytest.mark.asyncio
async def test_golden_initial_acquire_and_exhaustion():
    bucket = AsyncTokenBucket(capacity=3.0, refill_rate=1.0)
    assert await bucket.acquire(2.0) is True
    assert await bucket.acquire(1.0) is True
    assert await bucket.acquire(0.5) is False

@pytest.mark.asyncio
async def test_golden_acquire_exceeding_capacity():
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=100.0)
    assert await bucket.acquire(3.0) is False
    assert await bucket.wait_for_tokens(3.0, timeout=0.1) is False

@pytest.mark.asyncio
async def test_golden_refill_caps_at_capacity():
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=50.0)
    assert await bucket.acquire(2.0) is True
    await asyncio.sleep(0.1)
    assert await bucket.acquire(2.0) is True
    assert await bucket.acquire(0.1) is False

@pytest.mark.asyncio
async def test_golden_wait_succeeds_after_refill():
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=20.0)
    assert await bucket.acquire(2.0) is True
    t0 = time.monotonic()
    ok = await bucket.wait_for_tokens(1.0, timeout=0.5)
    elapsed = time.monotonic() - t0
    assert ok is True
    assert elapsed < 0.4

@pytest.mark.asyncio
async def test_golden_wait_timeout_returns_false():
    bucket = AsyncTokenBucket(capacity=2.0, refill_rate=1.0)
    assert await bucket.acquire(2.0) is True
    assert await bucket.wait_for_tokens(1.0, timeout=0.0) is False
    assert await bucket.wait_for_tokens(2.0, timeout=0.05) is False

@pytest.mark.asyncio
async def test_golden_wait_does_not_starve_other_coroutines():
    bucket = AsyncTokenBucket(capacity=5.0, refill_rate=10.0)
    assert await bucket.acquire(4.0) is True  # 1.0 token left
    # Coroutine A waits for 4.0 tokens (~0.3s); must NOT hold lock while sleeping
    waiter = asyncio.create_task(bucket.wait_for_tokens(4.0, timeout=0.5))
    await asyncio.sleep(0.02)
    # Coroutine B should still be able to acquire the 1.0 available token immediately
    got_fast = await asyncio.wait_for(bucket.acquire(1.0), timeout=0.08)
    assert got_fast is True
    await waiter

@pytest.mark.asyncio
async def test_golden_concurrent_budget():
    bucket = AsyncTokenBucket(capacity=5.0, refill_rate=20.0)
    async def worker():
        return await bucket.acquire(1.0)
    results = await asyncio.gather(*[worker() for _ in range(10)])
    assert sum(1 for r in results if r) == 5
"""

# ==============================================================================
# 2. PROBE: TTLLRUCache (Razonamiento Algorítmico + Edge Cases)
# ==============================================================================

PROMPT_REASONING_ALGO = """Implement an O(1) LRU Cache with per-entry TTL expiration in Python.

Requirements:
1. Define class `TTLLRUCache`:
   - `__init__(self, capacity: int, default_ttl: float, time_fn: Callable[[], float] = time.monotonic)`:
     - `capacity >= 0`. If `capacity == 0`, `put` is a no-op and `get` always returns `None`.
     - `default_ttl > 0` in seconds.
     - `time_fn` is used for ALL time checks (never call `time.time()` or `time.monotonic()` directly instead of `time_fn()`).
   - `get(self, key: Any) -> Any`:
     - Returns `None` if `key` is missing or expired (`now >= expires_at`).
     - If expired, deletes the entry and returns `None`.
     - If valid, marks `key` as most-recently-used and returns its value.
   - `put(self, key: Any, value: Any, ttl: Optional[float] = None) -> None`:
     - Uses `ttl` if provided (not None), otherwise `default_ttl`.
     - If `ttl <= 0`, deletes `key` if present and does not store it.
     - Updating an existing `key` updates its value, resets its expiration (`now + effective_ttl`), and marks it most-recently-used.
     - When full and inserting a new key, purge expired entries first; if still at capacity, evict the least-recently-used entry.
   - `size(self) -> int`:
     - Purges expired entries as of `time_fn()` and returns the count of currently live entries.

Output ONLY the executable Python implementation inside a single ```python block. Do NOT include any tests."""

GOLDEN_TESTS_TTL_LRU = """
import pytest

def test_golden_basic_lru_and_recency():
    now = [100.0]
    cache = TTLLRUCache(capacity=2, default_ttl=10.0, time_fn=lambda: now[0])
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "a" is now MRU, "b" is LRU
    cache.put("c", 3)           # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

def test_golden_update_existing_refreshes_ttl_and_recency():
    now = [0.0]
    cache = TTLLRUCache(capacity=2, default_ttl=5.0, time_fn=lambda: now[0])
    cache.put("a", 1)
    now[0] = 3.0
    cache.put("b", 2)
    cache.put("a", 10, ttl=10.0)  # now "b" is LRU, "a" expires at 13.0
    now[0] = 6.0
    assert cache.get("a") == 10   # "a" still alive and MRU; "b" is still LRU
    cache.put("c", 3)             # evicts "b" (LRU)
    assert cache.get("b") is None
    assert cache.get("c") == 3

def test_golden_ttl_expiration_and_size():
    now = [10.0]
    cache = TTLLRUCache(capacity=3, default_ttl=5.0, time_fn=lambda: now[0])
    cache.put("x", 100)
    cache.put("y", 200, ttl=2.0)
    assert cache.size() == 2
    now[0] = 12.0
    assert cache.get("y") is None
    assert cache.size() == 1
    now[0] = 15.0
    assert cache.size() == 0
    assert cache.get("x") is None

def test_golden_expired_evicted_before_live_lru():
    now = [0.0]
    cache = TTLLRUCache(capacity=2, default_ttl=10.0, time_fn=lambda: now[0])
    cache.put("live_lru", 1, ttl=20.0)
    cache.put("short_mru", 2, ttl=2.0)
    now[0] = 5.0  # short_mru is expired, live_lru is still alive
    cache.put("new_key", 3)
    assert cache.get("live_lru") == 1
    assert cache.get("new_key") == 3
    assert cache.get("short_mru") is None

def test_golden_zero_capacity_and_nonpositive_ttl():
    now = [0.0]
    c0 = TTLLRUCache(capacity=0, default_ttl=5.0, time_fn=lambda: now[0])
    c0.put("a", 1)
    assert c0.get("a") is None
    assert c0.size() == 0

    c1 = TTLLRUCache(capacity=2, default_ttl=5.0, time_fn=lambda: now[0])
    c1.put("k", 9)
    c1.put("k", 10, ttl=0.0)
    assert c1.get("k") is None
"""

# ==============================================================================
# 3. PROBE: Long-Context Cross-File Reasoning (Multi-Needle)
# ==============================================================================

def build_long_context_probe(target_tokens: int = 24576) -> tuple[str, dict]:
    """Construye un codebase sintético largo con 3 pistas interdependientes distantes."""
    # ~3.8 chars/token aprox en código Python/YAML
    filler_unit = (
        "def process_telemetry_batch_{idx}(records: list[dict], window_sec: int = 60) -> dict:\n"
        "    # Standard telemetry aggregation helper for internal metrics pipeline\n"
        "    total = sum(int(r.get('bytes', 0)) for r in records if r.get('status') == 200)\n"
        "    errors = sum(1 for r in records if int(r.get('status', 0)) >= 500)\n"
        "    return {{'batch': {idx}, 'window': window_sec, 'bytes': total, 'errors': errors}}\n\n"
    )
    needle_1 = (
        "# === FILE: config/tenants.yaml ===\n"
        "tenants:\n"
        "  beta-staging:\n"
        "    base_timeout_ms: 800\n"
        "    tier_multiplier: 2\n"
        "  acme-prod:\n"
        "    base_timeout_ms: 1200\n"
        "    tier_multiplier: 3\n"
        "# === END FILE ===\n\n"
    )
    needle_2 = (
        "# === FILE: services/gateway_overrides.py ===\n"
        "def compute_effective_timeout_ms(tenant: str, region: str, base_timeout_ms: int, tier_multiplier: int) -> int:\n"
        "    if tenant == 'acme-prod' and region == 'us-east':\n"
        "        return base_timeout_ms * tier_multiplier + 450\n"
        "    return base_timeout_ms * tier_multiplier\n"
        "# === END FILE ===\n\n"
    )
    needle_3 = (
        "# === FILE: workers/circuit_breaker.py ===\n"
        "# BUG_CODE: CB_OFF_BY_ONE_RETRY\n"
        "# Total worst-case budget for acme-prod in us-east = effective_timeout_ms + (max_retries * backoff_ms)\n"
        "MAX_RETRIES_PROD = 4\n"
        "BACKOFF_MS_PROD = 250\n"
        "# === END FILE ===\n\n"
    )

    target_chars = max(12000, int(target_tokens * 3.6))
    chunk_chars = len(filler_unit.format(idx=999))
    total_fillers = max(30, target_chars // chunk_chars)
    p1 = int(total_fillers * 0.15)
    p2 = int(total_fillers * 0.55)
    p3 = int(total_fillers * 0.85)

    parts = []
    for i in range(total_fillers):
        if i == p1:
            parts.append(needle_1)
        elif i == p2:
            parts.append(needle_2)
        elif i == p3:
            parts.append(needle_3)
        parts.append(filler_unit.format(idx=i))

    prompt = (
        "Analyze the following multi-file codebase snapshot and answer the exact calculation question at the end.\n\n"
        + "".join(parts)
        + "\nQUESTION:\n"
        "For tenant `acme-prod` in region `us-east`, compute:\n"
        "1. `effective_timeout_ms` using `config/tenants.yaml` and `services/gateway_overrides.py`.\n"
        "2. `total_budget_ms` using `effective_timeout_ms`, `MAX_RETRIES_PROD`, and `BACKOFF_MS_PROD` from `workers/circuit_breaker.py`.\n"
        "3. `bug_code` string from `workers/circuit_breaker.py`.\n\n"
        "Output ONLY a valid JSON object with exact keys: "
        '`{"effective_timeout_ms": <int>, "total_budget_ms": <int>, "bug_code": "<str>"}`.'
    )
    expected = {
        "effective_timeout_ms": 4050,
        "total_budget_ms": 5050,
        "bug_code": "CB_OFF_BY_ONE_RETRY",
    }
    return prompt, expected

# ==============================================================================
# 4. PROBE: Tool Calling / Strict JSON Schema
# ==============================================================================

PROMPT_TOOL_CALLING = """You are an autonomous DevOps/SWE agent. You must emit a strict JSON array of tool calls to diagnose and fix an incident.

Available tools:
1. `read_file`: {"path": string, "start_line": integer, "end_line": integer}
2. `run_tests`: {"target": string, "verbose": boolean}
3. `apply_patch`: {"path": string, "target": string, "replacement": string}

Incident:
`tests/test_auth.py` is failing because `src/auth/token.py` (lines 40-55) returns `exp <= now` instead of `exp < now`.
Emit an ordered plan of exactly 3 tool calls:
1. Read `src/auth/token.py` lines 40 to 55.
2. Patch `src/auth/token.py` replacing `return exp <= now` with `return exp < now`.
3. Run tests on `tests/test_auth.py` with `verbose` set to true.

Output ONLY a raw JSON array of objects, each with `{"tool": "<name>", "args": {...}}`. No markdown or prose."""

# ==============================================================================
# Evaluadores deterministas
# ==============================================================================

def extract_python_code(output_text: str) -> str:
    blocks = []
    in_block = False
    cur = []
    for line in output_text.splitlines():
        s = line.strip()
        if s.startswith("```python") or (not in_block and s == "```"):
            in_block = True
            cur = []
            continue
        if in_block and s.startswith("```"):
            in_block = False
            blocks.append("\n".join(cur))
            cur = []
            continue
        if in_block:
            cur.append(line)
    if in_block and cur:
        blocks.append("\n".join(cur))
    if blocks:
        return "\n\n".join(blocks)
    return "\n".join(l for l in output_text.splitlines() if not l.strip().startswith("```"))


def evaluate_golden_pytest(output_text: str, golden_tests: str, out_file: Path, timeout_sec: int = 25) -> dict:
    res = {
        "ast_valid": False,
        "lines_of_code": 0,
        "tests_collected": 0,
        "tests_passed": 0,
        "tests_failed": 0,
        "all_tests_pass": False,
        "score": 0.0,
        "error": None,
    }
    code = extract_python_code(output_text)
    lines = code.splitlines()
    res["lines_of_code"] = len(lines)

    ast_valid = False
    parsed = code
    for i in range(len(lines), 0, -1):
        cand = "\n".join(lines[:i])
        try:
            ast.parse(cand)
            ast_valid = True
            parsed = cand
            break
        except SyntaxError:
            pass

    res["ast_valid"] = ast_valid
    if not ast_valid:
        res["error"] = "SyntaxError: No valid Python AST"
        return res

    out_file.parent.mkdir(parents=True, exist_ok=True)
    full_suite = f"import time\nfrom typing import Any, Callable, Optional\n\n{parsed}\n\n{golden_tests}\n"
    out_file.write_text(full_suite, encoding="utf-8")

    try:
        cmd = [
            "uv", "tool", "run", "--with", "pytest-asyncio",
            "pytest", str(out_file), "-o", "asyncio_mode=auto", "-q", "--tb=short"
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        out = proc.stdout + proc.stderr
        for line in out.splitlines():
            p = re.search(r"(\d+)\s+passed", line)
            f = re.search(r"(\d+)\s+failed", line)
            e = re.search(r"(\d+)\s+error", line)
            if p:
                res["tests_passed"] = int(p.group(1))
            if f:
                res["tests_failed"] += int(f.group(1))
            if e:
                res["tests_failed"] += int(e.group(1))
        res["tests_collected"] = res["tests_passed"] + res["tests_failed"]
        if res["tests_collected"] > 0 and res["tests_failed"] == 0:
            res["all_tests_pass"] = True
        if res["tests_collected"] > 0:
            res["score"] = round(100.0 * res["tests_passed"] / res["tests_collected"], 1)
        res["pytest_summary"] = out.strip().splitlines()[-1] if out.strip() else ""
    except subprocess.TimeoutExpired:
        res["error"] = f"TimeoutExpired (>{timeout_sec}s): probable deadlock"
    except Exception as exc:
        res["error"] = str(exc)
    return res


def _extract_json_obj(text: str):
    clean = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", clean)
    if m:
        clean = m.group(1).strip()
    try:
        return json.loads(clean)
    except Exception:
        m2 = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", clean)
        if m2:
            try:
                return json.loads(m2.group(1))
            except Exception:
                return None
    return None


def evaluate_long_context(output_text: str, expected: dict) -> dict:
    parsed = _extract_json_obj(output_text)
    if not isinstance(parsed, dict):
        return {"valid_json": False, "matched_fields": 0, "total_fields": 3, "score": 0.0, "parsed": None}
    matched = 0
    for k, v in expected.items():
        if parsed.get(k) == v:
            matched += 1
    return {
        "valid_json": True,
        "matched_fields": matched,
        "total_fields": len(expected),
        "score": round(100.0 * matched / len(expected), 1),
        "parsed": parsed,
    }


def evaluate_tool_calling(output_text: str) -> dict:
    parsed = _extract_json_obj(output_text)
    if not isinstance(parsed, list):
        return {"valid_json": False, "checks_passed": 0, "total_checks": 4, "score": 0.0}
    checks = 0
    if len(parsed) == 3:
        checks += 1
    if len(parsed) >= 1 and isinstance(parsed[0], dict) and parsed[0].get("tool") == "read_file":
        a0 = parsed[0].get("args") or {}
        if a0.get("path") == "src/auth/token.py" and a0.get("start_line") == 40 and a0.get("end_line") == 55:
            checks += 1
    if len(parsed) >= 2 and isinstance(parsed[1], dict) and parsed[1].get("tool") == "apply_patch":
        a1 = parsed[1].get("args") or {}
        if a1.get("path") == "src/auth/token.py" and "exp <= now" in str(a1.get("target", "")) and "exp < now" in str(a1.get("replacement", "")):
            checks += 1
    if len(parsed) >= 3 and isinstance(parsed[2], dict) and parsed[2].get("tool") == "run_tests":
        a2 = parsed[2].get("args") or {}
        if a2.get("target") == "tests/test_auth.py" and a2.get("verbose") is True:
            checks += 1
    return {
        "valid_json": True,
        "checks_passed": checks,
        "total_checks": 4,
        "score": round(100.0 * checks / 4.0, 1),
    }


def compute_composite_score(probes: dict) -> float:
    weights = {
        "swe_concurrency_golden": 0.25,
        "reasoning_algo_golden": 0.30,
        "long_context_needle": 0.25,
        "tool_calling_json": 0.20,
    }
    total = 0.0
    for name, w in weights.items():
        total += w * float((probes.get(name) or {}).get("score", 0.0))
    return round(total, 1)
